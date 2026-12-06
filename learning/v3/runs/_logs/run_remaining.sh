#!/bin/bash
# Цепочка остальных расчётов пп.10–11 (возобновление после сбоя 05.12.2026 16:17,
# когда сессия на ПК оборвалась вместе с запущенными свипами).
# Порядок: v3 стадия 1 (вход → форма → потери и выбор эпохи) → новые методы v4
# → отбор и комбинации стадии 2 → варианты методов v4 → диагностика предела
# данных v5 (кривые обучения, случайные метки, кросс-валидация по сериям,
# финальные кандидаты).
#
# Останавливается на первом сбое: флаг этапа ставится только после успешного
# завершения всех его планов. Готовые seed свипы пропускают, поэтому после нового
# сбоя сценарий запускается тем же способом и продолжает с места остановки.
#
# Запуск из корня проекта — только как пользовательская служба systemd, а не из
# командного окна агента: запущенное из его команд остаётся в контрольной группе
# сервера zcode (даже через setsid nohup) и гибнет вместе с сервером, а сервер
# 05.12.2026 дважды падал от нехватки памяти. Служба живёт в собственной группе:
#   P=<корень проекта>; systemd-run --user --collect --unit=drone-items10-11 \
#       --working-directory="$P" --property=MemoryMax=9G \
#       --property=StandardOutput=append:$P/learning/v3/runs/_logs/_chain_remaining.out \
#       --property=StandardError=append:$P/learning/v3/runs/_logs/_chain_remaining.out \
#       bash learning/v3/runs/_logs/run_remaining.sh
# Останов: systemctl --user stop drone-items10-11 (готовые seed сохранены, повторный
# запуск продолжает с места остановки). Другие тяжёлые расчёты одновременно с
# цепочкой не запускать — см. «Порог памяти» ниже.
cd "$(dirname "$0")/../../../.." || exit 1

PY=.venv-gpu/bin/python
L3=learning/v3/runs/_logs
L4=learning/v4/runs/_logs
L5=learning/v5/runs/_logs
CHAIN=$L3/_chain_remaining.log

log() { echo "[$(date '+%d.%m %H:%M:%S')] $*" >> $CHAIN; }
stop() { log "ОСТАНОВ на: $1 — цепочка не завершена, флаги следующих этапов не выставлены"; exit 1; }

# Один план: $1 — этап (v3, v4, v5), $2 — план, $3 — журнал плана.
sweep() {
    local runner=learning/$1/run_sweep.py
    [ "$1" = v3 ] && runner=learning/v3/sweep.py
    wait_memory
    log "старт: $1 план $2"
    $PY $runner --plan $2 --device cuda --workers 3 >> $3 2>&1
    local rc=$?
    log "конец: $1 план $2 (код $rc)"
    [ $rc -eq 0 ] || stop "$1 план $2"
}

# Порог памяти. Свип держит в памяти все окна и все варианты признаков плана — до
# 7 ГБ (план «Вход»), и 05.12.2026 три запуска погибли от нехватки оперативной
# памяти (15 ГБ на машине), когда свип делил её с другими расчётами: ядро убивало
# процесс свипа, а вместе с ним падала сессия агента. Поэтому перед каждым свипом
# ждём, пока свободно не меньше 8 ГБ. Службе запуска задан и потолок MemoryMax:
# при превышении погибает цепочка (она возобновима), а не машина.
MIN_FREE_MB=8000
wait_memory() {
    local free_mb waited=0
    while :; do
        free_mb=$(awk '/^MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
        [ "$free_mb" -ge "$MIN_FREE_MB" ] && break
        [ $waited -eq 0 ] && log "ждём память: свободно $free_mb МБ, нужно $MIN_FREE_MB МБ"
        sleep 20
        waited=1
    done
    [ $waited -eq 1 ] && log "память освободилась: $free_mb МБ"
    return 0
}

log "=== старт цепочки: $(hostname), torch $($PY -c 'import torch; print(torch.__version__)')"

# Стадия 1 этапа v3. «Вход» — возобновление (готовые seed пропускаются);
# новые методы v4 — сразу за ним: план короткий, ошибки необкатанных моделей видны рано.
sweep v3 03_input.json       $L3/03_input.log
sweep v4 00_methods.json     $L4/00_methods.log
sweep v3 04_shape.json       $L3/04_shape.log
sweep v3 05_loss_select.json $L3/05_loss_select.log
date > $L3/_done.flag
log "стадия 1 этапа v3 завершена"

# Стадия 2: отбор факторов по val (test не участвует) и комбинации победителей.
log "старт: отбор стадии 2"
$PY learning/v3/experiments/stage2.py > $L3/stage2_selection.log 2>&1 || stop "отбор стадии 2"
sweep v3 06_stage2_protocol.json $L3/06_stage2_protocol.log
sweep v3 07_stage2_honest.json    $L3/07_stage2_honest.log
date > $L3/_done_stage2.flag
log "стадия 2 этапа v3 завершена"

$PY learning/v3/collect.py >> $CHAIN 2>&1 || stop "сводные таблицы v3"
sweep v4 01_variants.json $L4/01_variants.log
$PY learning/v4/collect.py >> $CHAIN 2>&1 || stop "сводные таблицы v4"

# Диагностика предела данных: кандидаты v5 берутся из итогов стадии 2,
# поэтому планы пересобираются здесь, а не заранее.
log "старт: планы v5"
$PY learning/v5/experiments/plans.py > $L5/plans.log 2>&1 || stop "планы v5"
for plan in 00_learning_curves 01_random_labels 02_true_labels_long 03_loso 04_final; do
    sweep v5 $plan.json $L5/$plan.log
done
$PY learning/v5/diagnostics/loso_probe.py      > $L5/loso_probe.log      2>&1 || stop "loso_probe"
$PY learning/v5/diagnostics/error_structure.py > $L5/error_structure.log 2>&1 || stop "error_structure"
$PY learning/v5/collect.py >> $CHAIN 2>&1 || stop "сводные таблицы v5"
date > $L5/_done.flag
log "=== ВСЁ: цепочка пп.10–11 завершена"
