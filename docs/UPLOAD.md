# Uploading the combined repository

Target repository: https://github.com/asnoer-bot/global-exercise-opportunity

## Prerequisites

Use an account with write access to the target repository. Install Git and Git LFS. Check the account's available Git LFS storage and bandwidth before pushing: this collection includes several gigabytes of spatial data. GitHub rejects ordinary Git files over 100 MiB; .gitattributes routes GeoTIFF, GeoJSON and ZIP files to LFS. Do not upload this collection using browser drag-and-drop.

## Safely add this collection

First inspect the remote repository. If it already contains commits, clone it into a new local directory, copy this distribution's contents into that checkout without replacing .git, review the changes, and commit on a new branch. Do not force-push or replace existing history.

```bash
git clone https://github.com/asnoer-bot/global-exercise-opportunity.git
cd global-exercise-opportunity
git switch -c publication-package-20261103
# Copy the combined distribution here, excluding its .git directory.
git lfs install --local
git add .
git lfs ls-files
git diff --cached --stat
git commit -m "Add combined publication code and data package"
git push -u origin publication-package-20261103
```

If GitHub confirms that the target repository is empty, the already initialised local distribution can be used directly:

```bash
git lfs install --local
git add .
git lfs ls-files
git commit -m "Add combined publication code and data package"
git push -u origin main
```

Authentication is handled by Git Credential Manager or GitHub Desktop. Never place passwords or access tokens in files or paste them into public documentation. A failed unauthenticated lookup does not establish whether a repository is empty, private or absent; confirm access first.

## Validate and publish

Run python tools/validate_package.py, and optionally add --hash for full checksums. Review data scope, licences and final citation metadata. Check that actual LFS objects are available after pushing by cloning into a separate checkout and running git lfs pull. Once finalised, archive the release in an appropriate persistent repository and add its DOI to the manuscript and README.

## Alternative data hosting

If Git LFS quota is insufficient, retain the complete local package and deposit large spatial data in a suitable research repository. Publish the code and smaller source tables on GitHub with exact dataset links, versions and checksums. A separate data deposit is not created automatically by this package.
