# Verification workflow (human check)

OCR is never 100 % correct on every book. This workflow lets you check the text and
mark what you have confirmed, so you know exactly which lines are verified.

## Steps in the editor

1. Run OCR on the pages (▶ OCR; choose the engine in the header).
2. Open a page and read the lines. Fix a wrong line in its box.
3. Mark a line as correct with **✔** on the row, or press **Ctrl+Enter**
   (saves the line, marks it verified, moves to the next line).
4. **Verify page ✓** marks every line on the page. Use it only after you have read the whole page.
5. **Next unverified ✓** jumps to the next line that is not yet verified, and to the next page when the current one is done.

A verified line has a green bar on its left. The page list shows `✓ verified/total` for each page,
and the bar above the text shows the count for the current page.

## Export

In the export dialog, tick **Export verified lines only** to leave out every line that has not been checked.
Unchecked lines are then not in the file at all, so the file contains only text a person has confirmed.

## Notes

- Verifying a line does not change its text. Editing a line does not verify it; verify it explicitly.
- Verification is stored with the page's corrections (by page and line id), not per OCR engine run.
  If you re-run OCR with a different layout, line ids can change and verification has to be done again.
- A verified line can still be wrong if you missed the error. The check is only as good as your reading.
