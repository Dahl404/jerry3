/* Jerry-3 UI — braille-subpixel text.
 *
 * Glyphs are 3x5 bitmap dots (plus one descender row) plotted straight
 * into the room framebuffer's braille subpixel grid, so text on room
 * surfaces -- the computer monitor glass, the wall todo board -- is
 * geometry in the scene: it sits on the projected quad, scales with the
 * perspective, and is occluded by whatever the room draws in front of
 * it (Jerry's face/hands).
 *
 * A surface has a FIXED character grid (cols x rows). Resizing the
 * terminal only changes the dot resolution (integer glyph scale k): it
 * never changes how many characters the screen or the board holds.
 */
#ifndef JERRY3_UI_BTEXT_H
#define JERRY3_UI_BTEXT_H

#include <stdint.h>

/* glyph bitmap metrics in glyph dots */
#define BTEXT_GH 5   /* glyph rows (rows 0..4); row 5 is the descender row */
#define BTEXT_CW 4   /* cell advance x: 3 dots + 1 gap */
#define BTEXT_CH 7   /* cell advance y: 5 + descender + 1 gap */

/* control codes drawn as glyphs (used by the todo board markers) */
#define BTEXT_BOX    '\x01'
#define BTEXT_CHECK  '\x02'
#define BTEXT_BULLET '\x03'

typedef struct {
    int x0, y0, w, h; /* surface rect in framebuffer subpixels */
    int cols, rows;   /* fixed character grid */
    int k;            /* glyph scale: >=1 full bitmap, 0 = dense (downsampled) */
    float cw, ch;     /* cell pitch in dots: w/cols, h/rows */
} btext_surf_t;

/* Lay out a fixed cols x rows character grid inside a w x h dot rect. */
void btext_surface(btext_surf_t *s, int x0, int y0, int w, int h,
                   int cols, int rows);

/* Plot one character cell (col,row). cp is ASCII or a BTEXT_* code. */
void btext_char(float *bright, unsigned char *mat, int sw, int sh,
                const btext_surf_t *s, int col, int row, int cp,
                unsigned char material, float lum);

/* Plot text starting at cell (col,row), clipped to max_cols and to the
   surface. Non-ASCII UTF-8 decodes to one '?' per codepoint. Returns
   the number of columns used. */
int btext_text(float *bright, unsigned char *mat, int sw, int sh,
               const btext_surf_t *s, int col, int row,
               const char *text, int max_cols,
               unsigned char material, float lum);

/* Horizontal rule through the middle of text row `row`, from cell col0
   (inclusive) to col1 (exclusive): red strikethrough on a done todo. */
void btext_hrule(float *bright, unsigned char *mat, int sw, int sh,
                 const btext_surf_t *s, int col0, int col1, int row,
                 unsigned char material, float lum);

#endif /* JERRY3_UI_BTEXT_H */
