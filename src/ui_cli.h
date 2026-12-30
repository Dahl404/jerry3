/* Jerry-3 — `jerry3 ui`: ncurses phone-first TUI front end for the agent.
 * Implemented in ui_cli.c; keeps src/ui/ itself model-independent. */
#ifndef JERRY3_UI_CLI_H
#define JERRY3_UI_CLI_H

/* CLI entry (`jerry3 ui -m <model.gguf> ...`). */
int ui_cli_main(int argc, char **argv, const char *npu_libs_dir);

#endif /* JERRY3_UI_CLI_H */
