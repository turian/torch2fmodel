package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
)

func main() {
	if os.Getenv("DEVBOX_DATA_DIR") == "" || os.Getenv("DEVBOX_OUT_DIR") == "" {
		fmt.Fprintln(os.Stderr, "TorchLean requires devbox input and output directories.")
		os.Exit(2)
	}
	args := []string{"experiments/torchlean/run.py"}
	_, markerErr := os.Stat(filepath.Join(os.Getenv("DEVBOX_DATA_DIR"), "first-slice"))
	if len(os.Args) == 2 && os.Args[1] == "torch-only" {
		args = []string{"experiments/first-slice/run.py", "--torch-only"}
	} else if markerErr == nil {
		args = []string{"experiments/first-slice/run.py"}
	}
	cmd := exec.Command("python3", args...)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		if failure, ok := err.(*exec.ExitError); ok {
			os.Exit(failure.ExitCode())
		}
		os.Exit(1)
	}
}
