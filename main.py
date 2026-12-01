from app.gui import TrafficApp


if __name__ == "__main__":
    app = TrafficApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
