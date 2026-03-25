#!/usr/bin/env python3
"""Convert decimal values in a CSV file to binary."""

import sys


def decimal_to_binary(value):
    """Convert a decimal integer to 64-bit 2's complement binary string."""
    num = int(value)
    if num < 0:
        # 2's complement for negative numbers
        num = (1 << 64) + num
    return format(num, "064b")


def main():
    input_file = r"C:\Users\Alchemy\Desktop\workbench\slime_4x4_results.txt"
    output_file = r"C:\Users\Alchemy\Desktop\workbench\slime_4x4_results_binary.txt"

    with open(input_file, "r") as f_in, open(output_file, "w") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                f_out.write("\n")
                continue

            values = line.split(",")
            binary_values = [decimal_to_binary(v) for v in values]
            f_out.write(",".join(binary_values) + "\n")

    print(f"Converted {input_file} to binary")
    print(f"Output written to {output_file}")


if __name__ == "__main__":
    main()
