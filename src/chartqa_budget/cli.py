"""Command-line entry point; help does not load GPU libraries."""

import argparse


def main():
    parser = argparse.ArgumentParser(description="ChartQA hardware transfer benchmark")
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare", help="Restore images using local phase 3 artifacts")
    prepare.add_argument("--out", default="data/phase4")
    prepare.add_argument("--n-images", type=int, default=20)
    diagnose = commands.add_parser("diagnose", help="Run CUDA and NF4 smoke checks")
    diagnose.add_argument("--out", default="results/phase4_diagnostic")
    run = commands.add_parser("run", help="Run or resume a hardware experiment")
    run.add_argument("--data", default="data/phase4")
    run.add_argument("--out", required=True)
    run.add_argument(
        "--mode", choices=["nf4_fp16", "nf4_fp32", "fp16", "cpu_fp32"], default="nf4_fp16"
    )
    run.add_argument("--expected-gpu", default="GTX 1060")
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--cpu-threads", type=int, default=4)
    analyze = commands.add_parser("analyze", help="Analyze complete runs locally")
    analyze.add_argument("runs", nargs="+")
    analyze.add_argument("--out", default="results/phase4_analysis")
    analyze.add_argument("--hourly-rate-eur", type=float)
    analyze.add_argument("--electricity-eur-kwh", type=float)
    args = parser.parse_args()
    if args.stage == "run" and (args.repeats < 1 or args.cpu_threads < 1):
        parser.error("--repeats and --cpu-threads must be positive")
    from . import phase4

    if args.stage == "prepare":
        phase4.prepare_main(args.out, args.n_images)
    elif args.stage == "diagnose":
        phase4.diagnose(args.out)
    elif args.stage == "run":
        phase4.run(args)
    else:
        phase4.analyse_main(
            args.runs,
            args.out,
            hourly_rate_eur=args.hourly_rate_eur,
            electricity_eur_kwh=args.electricity_eur_kwh,
        )


if __name__ == "__main__":
    main()
