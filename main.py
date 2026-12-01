import sys

from ctcut.dicom import DicomError, check_bundled_decoders


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-decoders"]:
        try:
            check_bundled_decoders()
        except DicomError:
            raise SystemExit(1)
        raise SystemExit(0)

    from ctcut.app import main

    raise SystemExit(main())
