package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
)

func main() {
	torchOnly := len(os.Args) == 2 && os.Args[1] == "torch-only"
	dataDir, outDir := os.Getenv("DEVBOX_DATA_DIR"), os.Getenv("DEVBOX_OUT_DIR")
	if !torchOnly && (dataDir == "" || outDir == "") {
		fmt.Fprintln(os.Stderr, "Run this check on devbox. Only the standalone Torch check supports a plain worker.")
		os.Exit(2)
	}
	args := []string{"experiments/torchlean/run.py"}
	if torchOnly {
		args = []string{"experiments/first-slice/run.py", "--torch-only"}
	} else if _, err := os.Stat(filepath.Join(dataDir, "first-slice")); err == nil {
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
