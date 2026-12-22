"""Beginner-friendly command-line interface for NEXUS Desk."""
import argparse
import json

from . import config
from .database import get_db, list_tickets, save_ticket


def load_predictor():
    """Load the trained 3-model PyTorch predictor."""
    from .predictor import Predictor
    return Predictor()


def print_prediction(result):
    """Print a clean, readable summary of one ticket prediction."""
    print("-" * 50)
    print(f"Ticket:     {result['ticket']}")
    print(f"Topic:      {result['topic_group']} ({result['category_confidence']}%)")
    print(f"Priority:   {result['priority']} ({result['priority_confidence']}%)")
    print(f"Reason:     {result['priority_reason']} ({result['reason_confidence']}%)")
    print(f"Department: {result['department']} [{result['status']}]")
    print("-" * 50)


def interactive_menu():
    """Simple numbered menu for testing predictions and the SQLite database."""
    predictor = load_predictor()
    conn = get_db()
    try:
        while True:
            print("\n=== NEXUS Desk Menu ===")
            print("1) Predict a ticket (test only)")
            print("2) Add & save a ticket to database")
            print("3) List saved tickets")
            print("4) Quit")

            choice = input("Choose (1-4): ").strip()
            if choice == "1":
                text = input("Enter ticket text: ").strip()
                if text:
                    print_prediction(predictor.predict(text))
            elif choice == "2":
                text = input("Enter ticket text: ").strip()
                if text:
                    save_ticket(conn, predictor, text)
            elif choice == "3":
                list_tickets(conn)
            elif choice == "4":
                print("Goodbye!")
                break
            else:
                print("Please enter 1, 2, 3, or 4.")
    finally:
        conn.close()


def build_parser():
    """Define the CLI commands: train, predict, add, list, serve, menu."""
    parser = argparse.ArgumentParser(description="NEXUS Desk — AI Ticket Classifier")
    sub = parser.add_subparsers(dest="command", required=True)

    # python main.py train
    p_train = sub.add_parser("train", help="train Topic, Priority, and Reason models")
    p_train.add_argument("--csv", default=str(config.DEFAULT_CSV))
    p_train.add_argument("--epochs", type=int, default=config.EPOCHS)
    p_train.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)

    # python main.py predict "My laptop Wi-Fi is not working"
    p_predict = sub.add_parser("predict", help="classify one or more ticket texts")
    p_predict.add_argument("text", nargs="+")
    p_predict.add_argument("--json", action="store_true", help="print JSON output")

    # python main.py add "Need VPN access"
    p_add = sub.add_parser("add", help="classify and save ticket(s) to support.db")
    p_add.add_argument("text", nargs="+")

    # python main.py list
    sub.add_parser("list", help="show all saved tickets in support.db")

    # python main.py serve
    p_serve = sub.add_parser("serve", help="run the NEXUS Desk Flask website")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=5000)

    # python main.py menu
    sub.add_parser("menu", help="open interactive menu")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cmd = args.command

    if cmd == "train":
        from .train import train
        train(args.csv, epochs=args.epochs, batch_size=args.batch_size)

    elif cmd == "predict":
        predictor = load_predictor()
        for text in args.text:
            result = predictor.predict(text)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print_prediction(result)

    elif cmd == "add":
        predictor = load_predictor()
        conn = get_db()
        try:
            for text in args.text:
                save_ticket(conn, predictor, text)
        finally:
            conn.close()

    elif cmd == "list":
        conn = get_db()
        try:
            list_tickets(conn)
        finally:
            conn.close()

    elif cmd == "serve":
        from web_app import app
        print(f"\n  NEXUS Desk running at http://{args.host}:{args.port}\n")
        app.run(host=args.host, port=args.port, debug=False)

    elif cmd == "menu":
        interactive_menu()
