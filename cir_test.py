import matplotlib.pyplot as plt

# Đọc file
with open("cir.txt", "r") as f:
    values = [float(line.strip()) for line in f if line.strip()]

# Trục X = số thứ tự dòng
x = range(1, len(values) + 1)

# Vẽ đồ thị
plt.plot(x, values)

plt.xlabel("Line")
plt.ylabel("Value")
plt.title("Data from TXT file")
plt.grid(True)

plt.show()
