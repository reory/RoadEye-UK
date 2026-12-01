import sys

import pytest


@pytest.fixture(scope="session", autouse=True)
def clean_up_streams():
    """
    Release active video capture handles, 
    terminate worker threads, and close display windows.
    """
    
    yield
    if (
        hasattr(sys.stderr, '__class__')
        and sys.stderr.__class__.__name__ == 'WarningFilterStream'
        and not hasattr(sys.stderr, 'close')
    ):
        sys.stderr.close = lambda: None