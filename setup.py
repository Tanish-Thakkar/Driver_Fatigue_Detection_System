"""
setup.py
─────────
Package setup for the Driver Fatigue Detection System.
"""

from setuptools import setup, find_packages

setup(
    name="driver_fatigue_detection",
    version="1.0.0",
    description="Real-time driver fatigue detection using computer vision and LSTM",
    author="Driver Safety Systems",
    python_requires=">=3.9",
    packages=find_packages(exclude=["tests*"]),
    install_requires=[
        "opencv-python>=4.8.0",
        "mediapipe>=0.10.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "tensorflow>=2.13.0",
        "keras>=2.13.0",
        "firebase-admin>=6.2.0",
        "PyQt5>=5.15.9",
        "pyqtgraph>=0.13.3",
        "SQLAlchemy>=2.0.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "imutils>=0.5.4",
        "Pillow>=10.0.0",
    ],
    entry_points={
        "console_scripts": [
            "fatigue-detect=main:main",
            "fatigue-train=train:main",
            "fatigue-demo=demo:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
