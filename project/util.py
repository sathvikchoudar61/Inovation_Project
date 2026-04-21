import os
import pickle
from pathlib import Path

import tkinter as tk
from tkinter import messagebox
import face_recognition


def get_button(window, text, color, command, fg='white'):
    button = tk.Button(
                        window,
                        text=text,
                        activebackground="black",
                        activeforeground="white",
                        fg=fg,
                        bg=color,
                        command=command,
                        height=2,
                        width=20,
                        font=('Helvetica bold', 20)
                    )

    return button


def get_img_label(window):
    label = tk.Label(window)
    label.grid(row=0, column=0)
    return label


def get_text_label(window, text):
    label = tk.Label(window, text=text)
    label.config(font=("sans-serif", 21), justify="left")
    return label


def get_entry_text(window):
    inputtxt = tk.Text(window,
                       height=2,
                       width=15, font=("Arial", 32))
    return inputtxt


def msg_box(title, description):
    messagebox.showinfo(title, description)


_EMBEDDINGS_CACHE = {}


def _load_known_embeddings(db_path):
    valid_files = []
    try:
        entries = sorted(os.listdir(db_path))
    except FileNotFoundError:
        return []

    for entry in entries:
        if not entry.endswith('.pickle'):
            continue
        file_path = os.path.join(db_path, entry)
        if not os.path.isfile(file_path):
            continue
        valid_files.append((entry, file_path))

    # Cache invalidation key: file path + modification time.
    cache_key = tuple((name, os.path.getmtime(path)) for name, path in valid_files)
    if cache_key in _EMBEDDINGS_CACHE:
        return _EMBEDDINGS_CACHE[cache_key]

    loaded = []
    for name, path in valid_files:
        safe_path = Path(path).resolve()
        if safe_path.suffix != '.pickle':
            continue
        try:
            with open(safe_path, 'rb') as file:
                embeddings = pickle.load(file)
            loaded.append((name, embeddings))
        except (OSError, pickle.UnpicklingError):
            # Skip corrupted/unreadable embedding files.
            continue

    _EMBEDDINGS_CACHE.clear()
    _EMBEDDINGS_CACHE[cache_key] = loaded
    return loaded


def recognize(img, db_path):
    embeddings_unknown = face_recognition.face_encodings(img)
    if len(embeddings_unknown) == 0:
        return 'no_persons_found'
    embeddings_unknown = embeddings_unknown[0]

    known_embeddings = _load_known_embeddings(db_path)
    if not known_embeddings:
        return 'unknown_person'

    # Pick the best (closest) embedding and accept only if
    # distance is below a stricter threshold to reduce false positives.
    best_distance = float('inf')
    best_name = None
    for name, embeddings in known_embeddings:
        distance = face_recognition.face_distance([embeddings], embeddings_unknown)[0]
        if distance < best_distance:
            best_distance = distance
            best_name = name

    strict_threshold = 0.42
    if best_name is None or best_distance > strict_threshold:
        return 'unknown_person'
    return best_name[:-7]