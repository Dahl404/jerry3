/* Jerry-3 — `jerry3 ui` stub for builds without ncurses (JERRY3_UI=OFF,
 * e.g. desktop dev/CI without libncurses-dev). The agent CLI is unaffected. */
#include "ui_cli.h"

#include <stdio.h>

int ui_cli_main(int argc, char **argv, const char *npu_libs_dir) {
    (void) argc;
    (void) argv;
    (void) npu_libs_dir;
    fprintf(stderr, "jerry3: ui not built in this binary (JERRY3_UI=OFF; "
                    "install ncurses headers and rebuild)\n");
    return 1;
}
