# NEXUS Desk — AI-Based Ticket Resolution & Staff Assignment

Classifies company support tickets using a three-model PyTorch + TF-IDF pipeline (**Topic**, **Priority**, and **Priority Reason**), routes them to the right department, assigns an available team member with a live resolution timer, and stores everything in SQLite.

## Project Structure

```text
main.py                  CLI entry point (train, predict, add, list, serve, menu)
web_app.py               Flask web application + staff allocation & countdown timers
templates/index.html     Clean responsive UI (desktop & mobile)
static/                  Stylesheet and lightweight live-timer JavaScript
ticket_system/
  config.py              Paths, hyperparameters, and department routing map
  preprocessing.py       Text cleaning (clean_text)
  model.py               TicketClassifier (3-layer PyTorch MLP: 6000 -> 512 -> 128)
  train.py               7-step training pipeline with early stopping & evaluation
  predictor.py           3-model inference (Topic, Priority, Priority Reason)
  database.py            SQLite storage (support.db)
  cli.py                 Beginner-friendly CLI commands & interactive menu
artifacts/               Trained model weights, TF-IDF vectorizer, encoders & config
```

## Quick Start

```powershell
pip install -r requirements.txt

# Train all 3 models (saves to artifacts/)
python main.py train

# Run the Flask website (http://127.0.0.1:5000)
python main.py serve

# Or test from the CLI
python main.py predict "My office laptop cannot connect to Wi-Fi after restart."
python main.py list
python main.py menu
```
