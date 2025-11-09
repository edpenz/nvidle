#!/usr/bin/env -S uv run --script

# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "nvidia-ml-py",
# ]
# ///

import argparse
import io
import signal
import sys

import pynvml


class Args(argparse.Namespace):
    minimum_fan_speed: int
    temperature_cutover: tuple[int, int]

    poll_sleep: float = 1.0


def __parse_args(args: list[str]) -> Args:
    parser = argparse.ArgumentParser(
        description="NVIDIA fan idler",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    def __parse_fan_speed(value: str) -> int:
        try:
            speed = int(value.rstrip("%"))
            if 30 <= speed <= 100:
                return speed
            else:
                raise ValueError("Fan speed out of range")
        except Exception as ex:
            raise argparse.ArgumentTypeError("Fan speed must be between 0 and 100") from ex

    def __parse_temperature_interval(value: str) -> tuple[int, int]:
        try:
            low, high = map(int, value.split("-"))
            return (low, high)
        except Exception as ex:
            raise argparse.ArgumentTypeError("Temperature must be an integer") from ex

    parser.add_argument(
        "minimum_fan_speed",
        metavar="SPEED",
        type=__parse_fan_speed,
        help="Minimum fan speed percentage (30-100)",
    )

    parser.add_argument(
        "temperature_cutover",
        type=__parse_temperature_interval,
        metavar="LOW-HIGH",
    )

    return parser.parse_args(args, Args())


def main(args: Args) -> int:
    temperature_cutover_low, temperature_cutover_high = args.temperature_cutover

    signals = [signal.SIGINT, signal.SIGTERM]
    signal.pthread_sigmask(signal.SIG_BLOCK, signals)

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    name = pynvml.nvmlDeviceGetName(gpu)
    fan_count = pynvml.nvmlDeviceGetNumFans(gpu)
    print("Managing", fan_count, "fans of", name)

    active_control_mode: int | None = None
    while True:
        current_fan_speed = pynvml.nvmlDeviceGetFanSpeedRPM(gpu)
        current_temperature = pynvml.nvmlDeviceGetTemperature(gpu, pynvml.NVML_TEMPERATURE_GPU)

        if (
            current_temperature >= temperature_cutover_high
            and active_control_mode != pynvml.NVML_FAN_POLICY_TEMPERATURE_CONTINOUS_SW
        ):
            print(f"Switching to auto at {current_temperature}°C, {current_fan_speed} RPM")
            active_control_mode = pynvml.NVML_FAN_POLICY_TEMPERATURE_CONTINOUS_SW
            for fan_index in range(fan_count):
                pynvml.nvmlDeviceSetFanControlPolicy(gpu, fan_index, active_control_mode)

        elif (
            current_temperature <= temperature_cutover_low
            and active_control_mode != pynvml.NVML_FAN_POLICY_MANUAL
        ):
            print(f"Switching to idle at {current_temperature}°C, {current_fan_speed} RPM")
            active_control_mode = pynvml.NVML_FAN_POLICY_MANUAL
            for fan_index in range(fan_count):
                pynvml.nvmlDeviceSetFanSpeed_v2(gpu, fan_index, args.minimum_fan_speed)

        if signal.sigtimedwait(signals, args.poll_sleep):
            break

    pynvml.nvmlShutdown()
    return 0


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(line_buffering=True)

    args = __parse_args(sys.argv[1:])
    exit_code = main(args)
    sys.exit(exit_code)
