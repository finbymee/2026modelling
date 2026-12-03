import argparse

from q3_study import run_full_study, write_all_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Q3 solver and validation.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    report, production = run_full_study(verbose=not args.quiet)
    write_all_outputs(report, production)
    print("Q3 production completed.")
    print(f"Drying time: {production.drying_time:.6f} s = {production.drying_time_hours:.8f} h")
    print(f"Final max moisture: {production.final_max_moisture:.10f}")
    print(f"Previous bracket max moisture: {production.previous_bracket_max_moisture:.10f}")


if __name__ == "__main__":
    main()
