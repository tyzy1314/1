"""Primary inference entrypoint for the full-image classifier runtime."""
import argparse
import json
import os
from pathlib import Path

from core.full_image_runtime import FullImageInferenceRuntime
from utils.config import get_config
from utils.logger import get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Run full-image Hyper-Vocal inference")
    parser.add_argument("--image", "-i", type=str, help="Single image path")
    parser.add_argument("--batch", "-b", type=str, help="Folder of images")
    parser.add_argument("--config", "-c", type=str, default="config.yaml", help="Config path")
    parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        choices=["convnext_tiny", "convnext_tiny_feature_fusion", "medclip_adapter"],
        help="Classifier architecture. Defaults to config.runtime.primary_architecture.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Override classifier checkpoint. Defaults to config primary path.",
    )
    parser.add_argument("--output", "-o", type=str, default=None, help="Output directory")
    parser.add_argument("--no-save", action="store_true", help="Do not save PNG/JSON outputs")
    return parser.parse_args()


def validate_args(args):
    if bool(args.image) == bool(args.batch):
        raise ValueError("Specify exactly one of --image or --batch")


def log_single_result(logger, result: dict):
    logger.info("Inference result")
    logger.info(f"  image: {result['image_path']}")
    logger.info(f"  prediction: {result['diagnosis']} ({result['confidence']:.4f})")
    logger.info(f"  architecture: {result['architecture']}")
    logger.info(f"  checkpoint: {result['checkpoint']}")


def log_batch_summary(logger, results: list):
    logger.info(f"Processed {len(results)} images")
    for row in results:
        logger.info(f"  {Path(row['image_path']).name}: {row['diagnosis']} ({row['confidence']:.4f})")


def main():
    args = parse_args()
    validate_args(args)

    config = get_config(args.config)
    logger = get_logger(
        log_dir=config.paths.get("log_dir", "logs"),
        level=config.get("logging.level", "INFO"),
    )
    output_dir = args.output or config.paths.get("output_dir", "output")

    runtime = FullImageInferenceRuntime(
        config_path=args.config,
        architecture=args.architecture,
        checkpoint=args.checkpoint,
    )

    if args.image:
        result = runtime.predict_image(args.image)
        log_single_result(logger, result)

        if not args.no_save:
            outputs = runtime.save_result(result, output_dir)
            logger.info(f"  saved image: {outputs['image_output']}")
            logger.info(f"  saved json: {outputs['json_output']}")
        return

    if not os.path.isdir(args.batch):
        raise FileNotFoundError(f"Batch folder not found: {args.batch}")

    results = runtime.predict_batch(args.batch)
    log_batch_summary(logger, results)

    if not args.no_save:
        os.makedirs(output_dir, exist_ok=True)
        for row in results:
            runtime.save_result(row, output_dir)
        summary_path = os.path.join(output_dir, "batch_predictions.json")
        with open(summary_path, "w", encoding="utf-8") as file_obj:
            json.dump(results, file_obj, indent=2, ensure_ascii=False)
        logger.info(f"Saved batch summary: {summary_path}")


if __name__ == "__main__":
    main()
