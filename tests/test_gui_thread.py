"""Progress from a plain thread reaches the GUI thread, in order.

Appose delivers an op's progress on its own reader thread, a plain Python
thread. superqt's ensure_main_thread, used for that before, crashed napari's
bundled app (PySide6) within seconds of training starting; the dev
environment's PyQt never did. Worth running under PySide6 as well.
"""

import threading

from napari_ai_lab.utilities.processor_thread import on_gui_thread

N = 5000


def _on_gui():
    return threading.current_thread() is threading.main_thread()


def test_calls_from_a_plain_thread_run_on_the_gui_thread_in_order(qtbot):
    seen = []
    report = on_gui_thread(lambda i, message: seen.append((i, _on_gui())))

    def reader():
        for i in range(N):
            report(i, f"epoch {i}")

    thread = threading.Thread(target=reader)
    thread.start()
    qtbot.waitUntil(lambda: len(seen) == N, timeout=30000)
    thread.join()

    assert [i for i, _ in seen] == list(range(N))
    assert all(on_gui for _, on_gui in seen)


def test_a_call_on_the_gui_thread_runs_at_once(qtbot):
    seen = []
    on_gui_thread(seen.append)(1)
    assert seen == [1]


def test_a_failing_call_does_not_stop_the_rest(qtbot):
    seen = []

    def on_progress(i):
        if i == 1:
            raise RuntimeError("the progress bar is gone")
        seen.append(i)

    report = on_gui_thread(on_progress)
    thread = threading.Thread(target=lambda: [report(i) for i in range(3)])
    thread.start()
    qtbot.waitUntil(lambda: seen == [0, 2], timeout=10000)
    thread.join()
