package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/kagent-dev/kagent/go/adk/pkg/runtime"
)

func main() {
	logLevel := flag.String("log-level", "", "Set the logging level (debug, info, warn, error)")
	host := flag.String("host", "", "Set the host address to bind to (default: empty, binds to all interfaces)")
	portFlag := flag.String("port", "", "Set the port to listen on (overrides runtime.port)")
	filepathFlag := flag.String("filepath", "/config", "Set the config directory path")
	flag.Parse()

	if err := runtime.Run(runtime.Options{
		LogLevel:  *logLevel,
		Host:      *host,
		Port:      *portFlag,
		ConfigDir: *filepathFlag,
	}); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
