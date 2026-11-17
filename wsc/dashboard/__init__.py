"""The live plant dashboard: the application chain running on a stream, served to a local web page.

    python -m wsc.dashboard        (started by dashboard.bat, run.bat dashboard and the GUI)

session.py   what is measured while a stream runs, the alert log, saving and the history of past runs
report.py    the PDF report of a run
explain.py   the "Explainable AI" page: test crops, Grad-CAM, objects of the current frame
server.py    the local HTTP server (127.0.0.1 only) and its page (static/)
"""
