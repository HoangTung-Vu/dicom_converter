"""
Minh hoạ lỗi: tại sao tk.IntVar() biến "0242" thành 162.

Chạy:  python3 test_intvar_octal.py

Nguyên nhân: IntVar.get() KHÔNG dùng int() của Python, mà nhờ Tcl
convert chuỗi -> số (Tcl_GetInt). Tcl coi chuỗi bắt đầu bằng số 0
(không phải 0x) là BÁT PHÂN (octal). => "0242" = 0o242 = 162.
"""
import tkinter as tk

CASES = ["0242", "0162", "0001", "010", "0900", "242"]


def demo_tcl_parser():
    """Đúng parser mà IntVar.get() gọi xuống, không cần X display."""
    interp = tk.Tcl()  # Tcl interpreter thuần, KHÔNG cần màn hình
    print("=== Cách IntVar parse (Tcl_GetInt) vs int() của Python ===")
    print(f"{'Nhập':<8}{'IntVar/Tcl':<14}{'Python int()':<14}{'Khớp?'}")
    print("-" * 45)
    for s in CASES:
        try:
            tcl_val = interp.getint(s)          # giống IntVar.get()
        except (tk.TclError, ValueError):
            tcl_val = "ERROR"                    # ví dụ "0900": 9 không hợp lệ trong octal
        py_val = int(s)                         # cách bản đã sửa dùng
        ok = "OK" if tcl_val == py_val else "<-- SAI (octal)"
        print(f"{s:<8}{str(tcl_val):<14}{str(py_val):<14}{ok}")


def demo_real_widgets():
    """Nếu có X display thì dựng widget thật để xem IntVar vs StringVar."""
    try:
        root = tk.Tk()
        root.withdraw()
    except tk.TclError as e:
        print(f"\n(Không có X display, bỏ qua demo widget thật: {e})")
        return

    print("\n=== Demo widget thật: gõ '0242' vào ô Entry ===")
    iv = tk.IntVar()
    e1 = tk.Entry(root, textvariable=iv)
    e1.delete(0, "end")          # xoá "0" mặc định của IntVar
    e1.insert(0, "0242")
    print(f"  IntVar    -> .get() = {iv.get()}   (BỊ SAI: octal 0o242)")

    sv = tk.StringVar()
    e2 = tk.Entry(root, textvariable=sv)
    e2.delete(0, "end")
    e2.insert(0, "0242")
    print(f"  StringVar -> .get() = {sv.get()!r} -> int() = {int(sv.get())}  (ĐÚNG)")
    root.destroy()


if __name__ == "__main__":
    demo_tcl_parser()
    demo_real_widgets()
    print("\nKết luận: dùng StringVar + int() (như bản end2end hiện tại) là đúng.")
