"""Три архитектуры детектора «дрон / не дрон» по окну — параметризованные.

Спецификации итерации 1 и v2 (раздел 6 саммари) здесь — значения по умолчанию:
при них состав слоёв и имена весов совпадают с learning/v2/models.py, чекпойнты
v2 загружаются строго и дают те же выходы (проверка — checks.py). Всё остальное
— параметры конфигурации: ширина, ядра, шаг, глубина, нормировка слоёв, dropout,
тип пулинга и голова. Новые методы (learning/v4) подключаются через register_model.

Вход: «wave» — сырая волна (B, 1, 16000); «mel» — Log-Mel карта (B, 1, полосы, кадры).
"""

import torch
from torch import nn


def _norm_layer(kind, channels, dims):
    """Слой нормировки активаций: batch (как в v2), group или ничего."""
    if kind == "batch":
        return nn.BatchNorm1d(channels) if dims == 1 else nn.BatchNorm2d(channels)
    if kind == "none":
        return None
    if kind == "group":
        groups = next((g for g in (8, 4, 2) if channels % g == 0), 1)
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"Неизвестная нормировка слоёв: {kind}")


def _pool1d(kind, size):
    return nn.MaxPool1d(size) if kind == "max" else nn.AvgPool1d(size)


class CNN1D(nn.Module):
    """Сырая волна → свёртки по времени с пулингом → сводка по времени → логит.

    paddings=(28, 4, 2) при kernels=(64, 9, 5) — не симметричные k//2 у первого
    слоя: так было в v2 (2000 отсчётов на выходе первого слоя), и это сохранено,
    чтобы базовый прогон совпадал с отчётом 04.
    """

    def __init__(self, channels=(16, 32, 64), kernels=(64, 9, 5), strides=(8, 1, 1),
                 paddings=(28, 4, 2), pools=(4, 4, 0), norm="batch", dropout=0.0,
                 pool_kind="max", head="avg"):
        super().__init__()
        parts = (channels, kernels, strides, paddings, pools)
        if len({len(part) for part in parts}) != 1:
            raise ValueError("channels, kernels, strides, paddings, pools должны быть одной длины")
        if head not in ("avg", "max", "avgmax"):
            raise ValueError(f"Неизвестная голова: {head}")

        layers = []
        in_channels = 1
        for out_channels, kernel, stride, padding, pool in zip(*parts):
            layers.append(nn.Conv1d(in_channels, out_channels, kernel,
                                    stride=stride, padding=padding))
            norm_module = _norm_layer(norm, out_channels, dims=1)
            if norm_module is not None:
                layers.append(norm_module)
            layers.append(nn.ReLU())
            if pool > 1:
                layers.append(_pool1d(pool_kind, pool))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)

        # Сводка по времени: среднее (как в v2), максимум или оба сразу.
        self.head = head
        self.pool = nn.AdaptiveAvgPool1d(1)
        width = channels[-1] * (2 if head == "avgmax" else 1)
        self.classifier = nn.Linear(width, 1)

    def forward(self, audio):
        features = self.features(audio)
        if self.head == "avg":
            summary = self.pool(features).squeeze(-1)
        elif self.head == "max":
            summary = nn.functional.adaptive_max_pool1d(features, 1).squeeze(-1)
        else:
            summary = torch.cat([self.pool(features).squeeze(-1),
                                 nn.functional.adaptive_max_pool1d(features, 1).squeeze(-1)], dim=1)
        # Один логит на окно. При обучении передаём его в BCEWithLogitsLoss.
        return self.classifier(summary).squeeze(-1)


class CNN2D(nn.Module):
    """Log-Mel карта → свёртки 2D с пулингом → сводка по времени и частоте → логит."""

    def __init__(self, channels=(16, 32, 64), kernels=(3, 3, 3), pools=(2, 2, 0),
                 norm="batch", dropout=0.0, pool_kind="max", head="avg"):
        super().__init__()
        if len(channels) != len(kernels) or len(channels) != len(pools):
            raise ValueError("channels, kernels и pools должны быть одной длины")
        if head not in ("avg", "max", "avgmax"):
            raise ValueError(f"Неизвестная голова: {head}")

        layers = []
        in_channels = 1
        for out_channels, kernel, pool in zip(channels, kernels, pools):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2))
            norm_module = _norm_layer(norm, out_channels, dims=2)
            if norm_module is not None:
                layers.append(norm_module)
            layers.append(nn.ReLU())
            if pool > 1:
                layers.append(nn.MaxPool2d(pool) if pool_kind == "max" else nn.AvgPool2d(pool))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)

        self.head = head
        self.pool = nn.AdaptiveAvgPool2d(1)
        width = channels[-1] * (2 if head == "avgmax" else 1)
        self.classifier = nn.Linear(width, 1)

    def forward(self, mel):
        features = self.features(mel)
        if self.head == "avg":
            summary = self.pool(features).squeeze(-1).squeeze(-1)
        elif self.head == "max":
            summary = nn.functional.adaptive_max_pool2d(features, 1).squeeze(-1).squeeze(-1)
        else:
            summary = torch.cat([self.pool(features).squeeze(-1).squeeze(-1),
                                 nn.functional.adaptive_max_pool2d(features, 1)
                                 .squeeze(-1).squeeze(-1)], dim=1)
        return self.classifier(summary).squeeze(-1)


class CRNN(nn.Module):
    """Log-Mel карта → свёртки 2D → усреднение по частоте → GRU по времени → логит."""

    def __init__(self, channels=(16, 32, 32), kernels=(3, 3, 3), pools=(2, 2, 0),
                 norm="batch", dropout=0.0, hidden=48, rnn_layers=1,
                 bidirectional=False, head="last"):
        super().__init__()
        if len(channels) != len(kernels) or len(channels) != len(pools):
            raise ValueError("channels, kernels и pools должны быть одной длины")
        if head not in ("last", "mean"):
            raise ValueError(f"Неизвестная голова: {head}")

        layers = []
        in_channels = 1
        for out_channels, kernel, pool in zip(channels, kernels, pools):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2))
            norm_module = _norm_layer(norm, out_channels, dims=2)
            if norm_module is not None:
                layers.append(norm_module)
            layers.append(nn.ReLU())
            if pool > 1:
                layers.append(nn.MaxPool2d(pool))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)

        # Усредняем частотную ось: остаётся последовательность (время, каналы).
        self.pool = nn.AdaptiveAvgPool2d((None, 1))
        # Dropout внутри GRU есть только между слоями; при одном слое PyTorch требует 0.
        self.gru = nn.GRU(input_size=channels[-1], hidden_size=hidden, num_layers=rnn_layers,
                          batch_first=True, bidirectional=bidirectional,
                          dropout=dropout if rnn_layers > 1 else 0.0)
        self.head = head
        self.bidirectional = bidirectional
        self.classifier = nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, mel):
        features = self.features(mel)
        sequence = self.pool(features).squeeze(-1).transpose(1, 2)  # (B, время, каналы)
        output, hidden = self.gru(sequence)
        if self.head == "last":
            # Двунаправленная GRU: последнее состояние прямой ветви и первое обратной.
            summary = torch.cat([hidden[-2], hidden[-1]], dim=1) if self.bidirectional else hidden[-1]
        else:
            summary = output.mean(dim=1)
        return self.classifier(summary).squeeze(-1)


MODEL_SPECS = {"1d_cnn": ("wave", CNN1D), "2d_cnn": ("mel", CNN2D), "crnn": ("mel", CRNN)}


def register_model(name, input_kind, model_class):
    """Подключить новый метод (learning/v4) к общему тренировочному циклу."""
    if name in MODEL_SPECS:
        raise ValueError(f"Имя модели уже занято: {name}")
    if input_kind not in ("wave", "mel"):
        raise ValueError(f"Неизвестный тип входа: {input_kind}")
    MODEL_SPECS[name] = (input_kind, model_class)


def build_model(name, params):
    """Модель по имени и параметрам конфигурации + тип её входа."""
    if name not in MODEL_SPECS:
        raise ValueError(f"Неизвестная модель: {name}. Известные: {sorted(MODEL_SPECS)}")
    input_kind, model_class = MODEL_SPECS[name]
    return model_class(**params), input_kind


def cost(model, input_kind, mel_shape=(64, 32)):
    """Параметры, MAC на окно и объём активаций батча 1 — аналитически, по хукам.

    Это оценка стоимости инференса на окно, а не замер на устройстве: про ESP32,
    память и задержку она ничего не утверждает (раздел 3 саммари). MAC считают
    только свёртки, полносвязные слои и GRU — нормы и ReLU пренебрежимо малы.
    Объём активаций — сумма выходов всех слоёв листа для одного окна: верхняя
    граница памяти на промежуточные тензоры, если их не освобождать по ходу.
    """
    macs = 0
    activation_bytes = 0
    seen = set()

    def leaf_hook(module, inputs, output):
        nonlocal macs, activation_bytes
        if id(module) in seen:
            return
        seen.add(id(module))
        per_sample = output[0]
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            macs += per_sample.numel() * module.weight[0].numel()
        elif isinstance(module, nn.Linear):
            macs += per_sample.numel() * module.in_features
        elif isinstance(module, nn.GRU):
            steps = inputs[0].shape[1]
            directions = 2 if module.bidirectional else 1
            macs += steps * 3 * module.hidden_size * (module.input_size + module.hidden_size) * directions
        activation_bytes += per_sample.numel() * per_sample.element_size()

    handles = [module.register_forward_hook(leaf_hook) for module in model.modules()
               if len(list(module.children())) == 0]
    device = next(model.parameters()).device
    sample = (torch.zeros(1, 1, 16_000, device=device) if input_kind == "wave"
              else torch.zeros(1, 1, *mel_shape, device=device))
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        model(sample)
    if was_training:
        model.train()
    for handle in handles:
        handle.remove()

    return {
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "macs": int(macs),
        "activation_bytes": int(activation_bytes),
    }


if __name__ == "__main__":
    # Контроль переноса: параметры и стоимость трёх спецификаций v2.
    expected = {"1D CNN": (CNN1D, 16_273), "2D CNN": (CNN2D, 23_585), "CRNN": (CRNN, 26_065)}
    for name, (cls, params_expected) in expected.items():
        model = cls().eval()
        with torch.inference_mode():
            logits = model(torch.zeros(2, 1, 16_000) if cls is CNN1D else torch.zeros(2, 1, 64, 32))
        params = sum(p.numel() for p in model.parameters())
        assert logits.shape == (2,) and params == params_expected, (name, params)
        info = cost(model, "wave" if cls is CNN1D else "mel")
        print(f"{name}: параметров {params}, MAC на окно {info['macs']:,}, "
              f"активации {info['activation_bytes'] / 1024:.0f} КБ")
