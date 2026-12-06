#!/bin/bash
# Стадия 2 этапа v3: дождаться стадии 1, собрать планы комбинаций по правилу
# experiments/stage2.py (отбор по val) и исполнить их по очереди на GPU.
# Запуск из корня проекта: nohup bash learning/v3/runs/_logs/run_stage2.sh &
cd "$(dirname "$0")/../../../.." || exit 1
LOGS=learning/v3/runs/_logs

while [ ! -f $LOGS/_done.flag ]; do sleep 30; done

.venv-gpu/bin/python learning/v3/experiments/stage2.py > $LOGS/stage2_selection.log 2>&1
if [ $? -ne 0 ]; then
    echo "генератор стадии 2 упал" >> $LOGS/stage2_selection.log
    exit 1
fi
for plan in 06_stage2_protocol 07_stage2_honest; do
    .venv-gpu/bin/python learning/v3/sweep.py --plan $plan.json --device cuda > $LOGS/$plan.log 2>&1
done
date > $LOGS/_done_stage2.flag
