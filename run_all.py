import argparse
import sys

from common.runtime import configure


def main():
    parser = argparse.ArgumentParser(description="Run the reproducible final assignment experiments")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--question", choices=("1", "2", "both"), default="both")
    args = parser.parse_args()
    config = configure()
    failures = []
    for question in ("1", "2"):
        if args.question not in (question, "both"):
            continue
        try:
            if question == "1":
                from Question_1_MLP.run_question1 import run
            else:
                from Question_2_CNN.run_question2 import run
            run(args.mode, config)
        except OSError as error:
            print(f"Question {question} could not run: {error}", file=sys.stderr, flush=True)
            failures.append(question)
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
