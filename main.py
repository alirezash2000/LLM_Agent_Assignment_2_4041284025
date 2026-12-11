import argparse
import asyncio
import json
from pathlib import Path
from dotenv import load_dotenv

from workflow import generate_story


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Children's Story Generator with AutoGen"
    )
    parser.add_argument("--input", required=True, help="Path to input JSON file")
    parser.add_argument("--output", required=True, help="Path to output JSON file")
    parser.add_argument("--log-dir", default="logs", help="Directory for interaction logs")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    log_dir = Path(args.log_dir)

    input_data = json.loads(input_path.read_text(encoding="utf-8"))
    result = asyncio.run(generate_story(input_data, log_dir))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
