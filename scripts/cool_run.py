"""Запуск одного модуля проекта с короткими паузами на macOS и Linux."""
import os
import signal
import subprocess
import sys
import time


WORK_SECONDS = 0.4
REST_SECONDS = 0.035
MAX_PAUSE_SHARE = 0.10


def pause_budget(elapsed, paused):
    """Оставляем запас под задержки планировщика, учитываем уже потраченные паузы."""
    active = elapsed - paused
    remaining = active * MAX_PAUSE_SHARE / (1 - MAX_PAUSE_SHARE) - paused
    return min(REST_SECONDS, max(0.0, remaining - 0.005))


def main():
    modules = ("src.eda", "src.pipeline", "src.ranking", "experiments.als_experiment", "experiments.als_ranking",
               "experiments.classifier", "unittest")
    if len(sys.argv) < 2 or sys.argv[1] not in modules:
        raise SystemExit("Укажи имя модуля и его аргументы. Доступны " + ", ".join(modules))
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"

    # Ограничиваем только наш дочерний процесс. Системные настройки не меняются.
    started = time.monotonic()
    paused = 0.0
    worker = subprocess.Popen([sys.executable, "-u", "-m", *sys.argv[1:]], env=env)
    try:
        while worker.poll() is None:
            time.sleep(WORK_SECONDS)
            if worker.poll() is not None:
                break
            tick = time.monotonic()
            rest = pause_budget(tick - started, paused)
            if not rest:
                continue
            try:
                worker.send_signal(signal.SIGSTOP)
                time.sleep(rest)
            finally:
                worker.send_signal(signal.SIGCONT)
            paused += time.monotonic() - tick
    except BaseException:
        if worker.poll() is None:
            worker.send_signal(signal.SIGCONT)
            worker.terminate()
        worker.wait()
        raise
    elapsed = time.monotonic() - started
    print(f"Прошло {elapsed:.1f} с, из них пауз {paused:.1f} с ({paused/elapsed:.1%})")
    return worker.returncode


if __name__ == "__main__":
    sys.exit(main())
