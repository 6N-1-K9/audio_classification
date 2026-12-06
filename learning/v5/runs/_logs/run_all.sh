#!/bin/bash
# Диагностики и финальные кандидаты v5: дождаться стадии 2 этапа v3 (кандидаты
# берутся из её итогов правилом experiments/stage2.py), собрать планы и исполнить
# их по очереди на GPU.
# Запуск из корня проекта: nohup bash learning/v5/runs/_logs/run_all.sh &
cd "$(dirname "$0")/../../../.." || exit 1
LOGS=learning/v5/runs/_logs

while [ ! -f learning/v3/runs/_logs/_done_stage2.flag ]; do sleep 30; done

.venv-gpu/bin/python learning/v5/experiments/plans.py > $LOGS/plans.log 2>&1
if [ $? -ne 0 ]; then
    echo "генератор планов v5 упал" >> $LOGS/plans.log
    exit 1
fi
for plan in 00_learning_curves 01_random_labels 02_true_labels_long 03_loso 04_final; do
    .venv-gpu/bin/python learning/v5/run_sweep.py --plan $plan.json --device cuda > $LOGS/$plan.log 2>&1
done
date > $LOGS/_done.flag
