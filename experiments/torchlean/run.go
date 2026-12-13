package main

import (
	"fmt"
	"os"
	"os/exec"
)

func main() {
	if os.Getenv("DEVBOX_DATA_DIR") == "" || os.Getenv("DEVBOX_OUT_DIR") == "" {
		fmt.Fprintln(os.Stderr, "TorchLean requires devbox input and output directories.")
		os.Exit(2)
	}
	cmd := exec.Command("python3", "experiments/torchlean/run.py")
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		if failure, ok := err.(*exec.ExitError); ok {
			os.Exit(failure.ExitCode())
		}
		os.Exit(1)
	}
}
