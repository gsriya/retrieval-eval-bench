"""Builds the corpus from the module docstrings of the installed Python standard library."""
import importlib
import re

MODULES = ("argparse csv json sqlite3 datetime pathlib re logging subprocess threading unittest collections "
           "itertools functools hashlib zipfile urllib.request http.server smtplib email socket shutil tempfile "
           "random statistics decimal fractions heapq uuid base64 pickle copy typing contextlib gzip tarfile "
           "configparser getpass secrets time calendar difflib string struct array concurrent.futures "
           "xml.etree.ElementTree html webbrowser traceback pdb timeit sched fnmatch os sys math cmath operator "
           "inspect weakref abc io").split()


def load():
    docs = []
    for name in MODULES:
        text = re.sub(r"\s+", " ", importlib.import_module(name).__doc__ or "").strip()[:1500]
        docs.append({"id": name, "text": text})
    return docs
