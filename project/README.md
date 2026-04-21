# Face Attendance App

PyQt-based face recognition attendance system with webcam capture.

## Features

- Register new users with face embedding storage
- Login / logout attendance events
- Duplicate event control window (configurable)
- Dashboard (daily summary)
- Log viewer with name filter
- CSV export for attendance logs
- User manager (list/delete users)
- Settings for camera index and duplicate-window minutes

## Requirements

- Python 3.9+
- A working webcam

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Notes

- User embeddings are stored in `db/*.pickle`.
- Class attendance logs are stored in `attendance/*.csv`.
- Class metadata is stored in `classes.json`.
- Runtime files are ignored by `.gitignore`.
- Current spoof detection in `test.py` is a placeholder and should be replaced with a real model.
