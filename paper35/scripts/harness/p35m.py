"""Paper 35 main run: the pilot harness (p35.py) unchanged, with the tokenizer directory taken from the environment,
so that each model family's prompts are rendered with its own tokenizer and chat template.
Used by prerender.py:  P35_PILOT=<family dir> P35_TOKENIZER_DIR=<model dir> python prerender.py --module p35m BLOCKS
The run step needs no tokenizer once the prompts are rendered, so cells are run with p35.py itself.
"""
import os
import p35
from p35 import *            # noqa: F401,F403  (BLOCKS, REND, tok, render ...)
p35.TOKENIZER_DIR = os.environ["P35_TOKENIZER_DIR"]
TOKENIZER_DIR = p35.TOKENIZER_DIR
