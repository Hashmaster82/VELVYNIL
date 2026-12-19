if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    from app.main import run

    raise SystemExit(run())
