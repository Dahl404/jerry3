# Jerry-3 UI module — standalone ncurses build (model-independent, no llama deps).
# Run from this directory:  make ui-demo  &&  ./ui_demo
CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11 -D_GNU_SOURCE
LDLIBS  ?= -lncursesw -lm -ldl -pthread

UI_SRCS := ui.c layout.c btext.c text.c theme.c face_panel.c face_art.c room3d.c room_gpu.c feed.c todo.c status.c input_bar.c
UI_OBJS := $(UI_SRCS:.c=.o)

all: ui_demo

ui_demo: $(UI_OBJS) demo.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

ui-demo: ui_demo

%.o: %.c $(wildcard *.h)
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f *.o ui_demo

.PHONY: all ui-demo clean
