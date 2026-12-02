import argparse
import json
from pathlib import Path

from .src.experiments import SECTIONS, STARTS, Experiment, restore, run_study
from .src.export import manifest_bytes, save_files, study_files
from .src.problems import FAMILIES, MatrixConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description="Вычислительные эксперименты с CG и PCG")
    parser.add_argument("--from-config", type=Path, help="Повторить запуск из experiment.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--study", nargs="+", choices=(*SECTIONS, "all"), default=["all"])
    parser.add_argument("--family", choices=FAMILIES, default="controlled")
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--kappa", type=float, default=1e4)
    parser.add_argument("--shift", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--method", choices=("CG", "PCG"), default="CG")
    parser.add_argument("--start", choices=STARTS, default="zero")
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sizes", nargs="+", type=int, default=Experiment.sizes)
    parser.add_argument("--tolerances", nargs="+", type=float, default=Experiment.tolerances)
    parser.add_argument("--kappas", nargs="+", type=float, default=Experiment.kappas)
    args = parser.parse_args(argv)
    try:
        if args.from_config:
            config, sections = restore(json.loads(args.from_config.read_text(encoding="utf-8")))
        else:
            matrix = MatrixConfig(args.family, args.n, args.kappa, args.shift, args.seed)
            config = Experiment(matrix=matrix, method=args.method, start=args.start,
                                epsilon=args.epsilon, max_iter=args.max_iter, repeats=args.repeats,
                                sizes=tuple(args.sizes), tolerances=tuple(args.tolerances),
                                kappas=tuple(args.kappas))
            sections = SECTIONS if "all" in args.study else tuple(dict.fromkeys(args.study))
        for section in sections:
            study = run_study(section, config)
            output = args.output / section
            save_files(output, study_files(study))
            print(f"{section}: {len(study.tables['summary'])} runs -> {output}")
        save_files(args.output, {"experiment.json": manifest_bytes(config, sections)})
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
