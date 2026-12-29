# Third-party notices

stratarustus is derived from **Strata** (https://github.com/Niko1221/Strata), pinned in `UPSTREAM.lock`.
Code ported or adapted from Strata keeps this licence. Every ported file names its upstream source path and commit in a header comment.
Strata's own third-party notices are in upstream `notices/`. Copy the relevant ones here when code that depends on them is ported.

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## NemoChonk picture reader (`crates/nemo-vision`)

- The method (image preparation, tower, merger) is ported from upstream Niko1221/Strata `engine/src/nemochonk/nc_mmproj.hpp`, commit 915679620f48 (MIT, as upstream).
- `third_party/stb_image.h` is Sean Barrett's `stb_image` 2.30, unchanged, taken from upstream's copy (MIT or public domain, at choice; the text is at the end of the file).
