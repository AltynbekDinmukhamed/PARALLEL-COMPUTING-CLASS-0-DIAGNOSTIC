# MPI Lab Workbook (Python / mpi4py)

## Установка (macOS)

    brew install open-mpi
    cd /Users/dimasaltynbek/Desktop/parallel-computing-class-0-diagnostic
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Запуск

    python3 run_all.py        # все 14 лабораторных
    python3 run_all.py 1 3    # только выбранные

run_all.py сохраняет вывод в logs/ и вставляет его в docstring каждого скрипта
(это и есть требуемый "captured terminal output" с вашими username, hostname и S).
Не меняйте имя компьютера и сеть между запусками: от hostname зависит S.

Один скрипт вручную:

    mpiexec --oversubscribe -n 6 python3 lab01_topology.py
    python3 lab02_eager_probe.py     # lab02 и lab07 сами запускают mpiexec

## Особенности macOS
Задание рассчитано на Linux. На macOS нельзя получить маску CPU affinity и
привязать процессы к ядрам: lab01 честно пишет "unavailable". Если преподаватель
требует именно маски, lab01 нужно запускать на Linux.
