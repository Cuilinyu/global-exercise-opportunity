# Package structure and interpretation

The combined distribution preserves both supplied collections under code/ and data/. Main data remain arranged by the four Results sections; source inputs and historical alternatives retain separate directories. No original input folder is moved or deleted.

The main file manifest indexes the actual files in this combined distribution. Nested inventories describe their own code or data subpackages. Historical source path strings are retained verbatim as provenance and are not execution paths for this repository.

Git LFS handles spatial files and archives. Files remain ordinary complete files in the working directory; Git records LFS pointers and uploads their objects separately. Do not edit pointer files as if they were scientific data.

Analysis scripts use English comments. Continent-batch scripts separate input/output purpose from the selected continent; other scripts retain configurable shortened paths. File names and extensions are retained. Some script filenames contain spaces; quote these filenames when invoking them. Repository navigation and user documentation are in English.
