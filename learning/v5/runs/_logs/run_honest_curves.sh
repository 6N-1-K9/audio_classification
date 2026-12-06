#!/bin/bash
# Кривые обучения «честной» задачи (learning/v5/diagnostics/honest_curves.py):
# три части параллельно, по два фолда в каждой (0 и 3, 1 и 4, 2 и 5); каждая пишет
# свой файл в learning/v5/results/honest_curves_part*.csv — при сборке таблицы
# файлы объединяются. Номера фолдов у всех частей общие, поэтому жребии совместимы.
#
# Код возврата ненулевой, если хотя бы одна часть упала.
#
# Запуск из корня проекта — только как пользовательская служба systemd
# (почему — в learning/v3/runs/_logs/run_remaining.sh):
#   P=<корень проекта>; systemd-run --user --collect --unit=drone-honest-curves \
#       --working-directory="$P" \
#       --property=StandardOutput=append:$P/learning/v5/runs/_logs/_honest_curves.out \
#       --property=StandardError=append:$P/learning/v5/runs/_logs/_honest_curves.out \
#       bash learning/v5/runs/_logs/run_honest_curves.sh
cd "$(dirname "$0")/../../../.." || exit 1

R=learning/v5/results
rc=0
for part in "0 3 part0-3" "1 4 part1-4" "2 5 part2-5"; do
    set -- $part
    .venv-gpu/bin/python learning/v5/diagnostics/honest_curves.py --device cuda \
        --folds $1 $2 --out $R/honest_curves_$3.csv > $R/honest_curves_$3.log 2>&1 &
done
for job in $(jobs -p); do
    wait "$job" || rc=1
done
echo "[$(date '+%d.%m %H:%M:%S')] honest_curves: все части завершены (код $rc)"
exit $rc
