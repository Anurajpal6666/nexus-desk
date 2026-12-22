"""Command-line interface for NEXUS Desk."""
import argparse
import json

from . import config
from .database import get_db, list_tickets, save_ticket


def _print_prediction(result):
    print(f"Ticket:      {result['ticket']}")
    print(f"Category:    {result['topic_group']} > {result['subcategory']} ({result['category_confidence']}%)")
    print(f"Priority:    {result['priority']} — {result['priority_reason']} ({result['priority_confidence']}%)")
    print(f"Routing:     {result['department']} [{result['status']}]")


def _load_predictor():
    from .predictor import Predictor
    return Predictor()


def interactive_menu(predictor=None):
    predictor = predictor or _load_predictor()
    conn = get_db()
    try:
        while True:
            print("\n=== Ticket System ===\n1) Predict\n2) Add ticket\n3) List tickets\n4) Quit")
            choice = input("Choose: ").strip()
            if choice == "1":
                text = input("Ticket text: ").strip()
                if text:
                    _print_prediction(predictor.predict(text))
            elif choice == "2":
                text = input("Ticket text: ").strip()
                if text:
                    save_ticket(conn, predictor, text)
            elif choice == "3":
                list_tickets(conn)
            elif choice == "4":
                break
            else:
                print("Invalid choice.")
    finally:
        conn.close()


def build_parser():
    parser = argparse.ArgumentParser(description="AI-based IT ticket classifier")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train Subcategory & Priority_Reason models")
    p_train.add_argument("--csv", default=str(config.DEFAULT_CSV))
    p_train.add_argument("--sub-epochs", type=int, default=config.SUB_EPOCHS)
    p_train.add_argument("--reason-epochs", type=int, default=config.REASON_EPOCHS)
    p_train.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)

    p_predict = sub.add_parser("predict", help="classify ticket text")
    p_predict.add_argument("text", nargs="+")
    p_predict.add_argument("--json", action="store_true", help="JSON output")

    p_add = sub.add_parser("add", help="classify, route, and save ticket(s)")
    p_add.add_argument("text", nargs="+", help="one or more ticket texts")

    sub.add_parser("list", help="list saved tickets")

    p_serve = sub.add_parser("serve", help="run Flask API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=5000)

    sub.add_parser("menu", help="interactive menu")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cmd = args.command

    if cmd == "train":
        from .train import train
        train(args.csv, sub_epochs=args.sub_epochs, reason_epochs=args.reason_epochs, batch_size=args.batch_size)
        return

    if cmd == "predict":
        predictor = _load_predictor()
        for text in args.text:
            result = predictor.predict(text)
            print(json.dumps(result) if args.json else "")
            if not args.json:
                _print_prediction(result)
        return

    if cmd == "add":
        predictor = _load_predictor()
        conn = get_db()
        try:
            for text in args.text:
                save_ticket(conn, predictor, text)
        finally:
            conn.close()
        return

    if cmd == "list":
        conn = get_db()
        try:
            list_tickets(conn)
        finally:
            conn.close()
        return

    if cmd == "serve":
        from .api import create_app
        create_app(_load_predictor()).run(host=args.host, port=args.port)
        return

    if cmd == "menu":
        interactive_menu()