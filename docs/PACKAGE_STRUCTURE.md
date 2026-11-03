# Package structure and interpretation

The combined distribution preserves both supplied collections under code/ and data/. Main data remain arranged by the four Results sections; source inputs and historical alternatives retain separate directories. No original input folder is moved or deleted.

The main file manifest indexes the actual files in this combined distribution. Nested inventories describe their own code or data subpackages. Historical source path strings are retained verbatim as provenance and are not execution paths for this repository.

Git LFS handles spatial files and archives. Files remain ordinary complete files in the working directory; Git records LFS pointers and uploads their objects separately. Do not edit pointer files as if they were scientific data.

Python scripts are preserved unchanged. Some script filenames contain spaces and some source comments retain their original language. Quote these filenames when invoking them. All repository-level navigation and user documentation are in English.
