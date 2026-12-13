package main

import (
	"fmt"
	"os"
	"os/exec"
)

func main() {
	if os.Getenv("DEVBOX_DATA_DIR") == "" || os.Getenv("DEVBOX_OUT_DIR") == "" {
		fmt.Fprintln(os.Stderr, "This experiment requires devbox input and output directories.")
		os.Exit(2)
	}
	script := "experiments/six-pairs/compare.py"
	if len(os.Args) == 2 && os.Args[1] == "alternatives" {
		script = "experiments/six-pairs/alternatives.py"
	} else if len(os.Args) == 2 && os.Args[1] == "sassec" {
		script = "experiments/six-pairs/sassec.py"
	}
	cmd := exec.Command("python3", script)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
