"""Optional third-party OCR engines (opt-in, local only).

The built-in CRNN model and EasyOCR stay where they were; this package holds
engines that run as an external program.  Nothing here is imported unless the
user picks that engine, so the core app keeps its small dependency set.
"""
