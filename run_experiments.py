"""Canonical experiment driver for the current full-image direction."""
import argparse
import json
import os
import subprocess
import sys

from utils.config import get_config


def parse_args():
    parser = argparse.ArgumentParser(description="Run standard Hyper-Vocal experiments")
    parser.add_argument("--config", "-c", default="config.yaml", help="Config path")
    parser.add_argument("--val-data", default="dataset_cls_final/val", help="Validation ImageFolder path")
    parser.add_argument(
        "--subset-output",
        default="tmp_eval_subset_val_fixed_cap10_seed20260322",
        help="Output directory for the fixed validation subset",
    )
    parser.add_argument("--cap-per-class", type=int, default=10, help="Max images per class for the fixed subset")
    parser.add_argument("--seed", type=int, default=20260322, help="Sampling seed for the fixed subset")
    parser.add_argument("--output-root", default="evaluation_results", help="Experiment output root")
    parser.add_argument("--skip-subset", action="store_true", help="Skip rebuilding the fixed subset")
    parser.add_argument("--skip-fixed", action="store_true", help="Skip fixed-subset evaluations")
    parser.add_argument("--skip-full", action="store_true", help="Skip full validation evaluations")
    parser.add_argument("--run-ablation", action="store_true", help="Also run ROI/system ablations")
    parser.add_argument("--run-feature-fusion", action="store_true", help="Run ConvNeXt + handcrafted feature fusion experiments")
    parser.add_argument(
        "--feature-fusion-checkpoint",
        default=None,
        help="Optional fusion checkpoint override. Defaults to config.paths.full_image_convnext_feature_fusion.",
    )
    return parser.parse_args()


def run_command(command):
    print(" ".join(command))
    subprocess.run(command, check=True)


def load_summary(summary_path: str):
    if not os.path.exists(summary_path):
        return None
    with open(summary_path, "r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def write_comparison_report(output_root: str, report_name: str, rows: list):
    os.makedirs(output_root, exist_ok=True)
    json_path = os.path.join(output_root, f"{report_name}.json")
    md_path = os.path.join(output_root, f"{report_name}.md")

    with open(json_path, "w", encoding="utf-8") as file_obj:
        json.dump(rows, file_obj, indent=2, ensure_ascii=False)

    lines = [
        f"# {report_name}",
        "",
        "| split | experiment | accuracy | error_count | summary |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | {row['experiment']} | {row['accuracy']:.4f} | {row['error_count']} | {row['summary_path']} |"
        )

    with open(md_path, "w", encoding="utf-8") as file_obj:
        file_obj.write("\n".join(lines) + "\n")


def main():
    args = parse_args()
    config = get_config(args.config)
    convnext_ckpt = config.get("paths.primary_classifier") or config.get("paths.full_image_convnext")
    medclip_ckpt = config.get("paths.full_image_medclip") or config.get("paths.model_c")
    fusion_ckpt = args.feature_fusion_checkpoint or config.get("paths.full_image_convnext_feature_fusion")
    python_exe = sys.executable
    comparison_rows = []

    if args.run_feature_fusion and (not fusion_ckpt or not os.path.exists(fusion_ckpt)):
        raise FileNotFoundError(f"Feature fusion checkpoint not found: {fusion_ckpt}")

    if not args.skip_subset:
        run_command([
            python_exe,
            "make_fixed_eval_subset.py",
            "--source", args.val_data,
            "--output", args.subset_output,
            "--cap-per-class", str(args.cap_per_class),
            "--seed", str(args.seed),
        ])

    if not args.skip_fixed:
        fixed_convnext_output = os.path.join(args.output_root, "full_image_convnext_fixed")
        run_command([
            python_exe,
            "evaluate.py",
            "--data", args.subset_output,
            "--config", args.config,
            "--architecture", "convnext_tiny",
            "--checkpoint", convnext_ckpt,
            "--output", fixed_convnext_output,
        ])
        fixed_medclip_output = os.path.join(args.output_root, "full_image_medclip_fixed")
        run_command([
            python_exe,
            "evaluate_full_image_classifier.py",
            "--data", args.subset_output,
            "--config", args.config,
            "--architecture", "medclip_adapter",
            "--checkpoint", medclip_ckpt,
            "--output", fixed_medclip_output,
        ])

        if args.run_feature_fusion:
            fixed_fusion_output = os.path.join(args.output_root, "full_image_convnext_feature_fusion_fixed")
            run_command([
                python_exe,
                "evaluate.py",
                "--data", args.subset_output,
                "--config", args.config,
                "--architecture", "convnext_tiny_feature_fusion",
                "--checkpoint", fusion_ckpt,
                "--output", fixed_fusion_output,
            ])

        if args.run_ablation:
            for mode in ["classifier_only", "roi_classifier_only", "full"]:
                run_command([
                    python_exe,
                    os.path.join("legacy", "roi_yolo_pipeline", "evaluate_roi_system.py"),
                    "--data", args.subset_output,
                    "--config", args.config,
                    "--mode", mode,
                    "--output", os.path.join(args.output_root, f"ablation_fixed_{mode}"),
                ])

        for experiment, output_dir in [
            ("convnext_tiny", fixed_convnext_output),
            ("medclip_adapter", fixed_medclip_output),
            ("convnext_tiny_feature_fusion", os.path.join(args.output_root, "full_image_convnext_feature_fusion_fixed")),
        ]:
            summary_path = os.path.join(output_dir, "summary.json")
            summary = load_summary(summary_path)
            if summary is None:
                continue
            comparison_rows.append({
                "split": "fixed_subset",
                "experiment": experiment,
                "accuracy": float(summary["accuracy"]),
                "error_count": int(summary["error_count"]),
                "summary_path": summary_path,
            })

    if not args.skip_full:
        full_convnext_output = os.path.join(args.output_root, "full_image_convnext_fullval")
        run_command([
            python_exe,
            "evaluate.py",
            "--data", args.val_data,
            "--config", args.config,
            "--architecture", "convnext_tiny",
            "--checkpoint", convnext_ckpt,
            "--output", full_convnext_output,
        ])
        full_medclip_output = os.path.join(args.output_root, "full_image_medclip_fullval")
        run_command([
            python_exe,
            "evaluate_full_image_classifier.py",
            "--data", args.val_data,
            "--config", args.config,
            "--architecture", "medclip_adapter",
            "--checkpoint", medclip_ckpt,
            "--output", full_medclip_output,
        ])

        if args.run_feature_fusion:
            full_fusion_output = os.path.join(args.output_root, "full_image_convnext_feature_fusion_fullval")
            run_command([
                python_exe,
                "evaluate.py",
                "--data", args.val_data,
                "--config", args.config,
                "--architecture", "convnext_tiny_feature_fusion",
                "--checkpoint", fusion_ckpt,
                "--output", full_fusion_output,
            ])

        if args.run_ablation:
            for mode in ["classifier_only", "roi_classifier_only", "full"]:
                run_command([
                    python_exe,
                    os.path.join("legacy", "roi_yolo_pipeline", "evaluate_roi_system.py"),
                    "--data", args.val_data,
                    "--config", args.config,
                    "--mode", mode,
                    "--output", os.path.join(args.output_root, f"ablation_fullval_{mode}"),
                ])

        for experiment, output_dir in [
            ("convnext_tiny", full_convnext_output),
            ("medclip_adapter", full_medclip_output),
            ("convnext_tiny_feature_fusion", os.path.join(args.output_root, "full_image_convnext_feature_fusion_fullval")),
        ]:
            summary_path = os.path.join(output_dir, "summary.json")
            summary = load_summary(summary_path)
            if summary is None:
                continue
            comparison_rows.append({
                "split": "full_validation",
                "experiment": experiment,
                "accuracy": float(summary["accuracy"]),
                "error_count": int(summary["error_count"]),
                "summary_path": summary_path,
            })

    if comparison_rows:
        write_comparison_report(args.output_root, "main_path_comparison", comparison_rows)


if __name__ == "__main__":
    main()
