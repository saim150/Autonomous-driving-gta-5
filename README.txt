# 🧠 Autonomous Driving in GTA V Using EfficientNet-B0

This project uses an EfficientNet-B0-based neural network to collect driving data in GTA V, train a model, and control a car autonomously using the trained model.

## 📁 Project Files

- `collect.py`: Collects training data while driving manually in GTA V.
- `EfficientNet-B0.py`: Defines and trains the EfficientNet-B0 model on collected data.
- `play.py`: Runs the trained model to drive the car autonomously in GTA V.

---

## 🛠 Requirements

You must have **GTA V** installed and the **Python environment** properly set up with required libraries.

### 🐍 Python Version

- Python 3.8 or later is recommended.

### 📦 Python Libraries

Install the required libraries using pip:

```bash
pip install numpy opencv-python tensorflow keyboard mss pygetwindow pyautogui
