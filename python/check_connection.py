
import pymysql

connection = pymysql.connect(
    host="localhost",
    user="root",
    password=input("Enter your MySQL password: "),
    database="industrial_pm",
    port=3306
)

print("Connected to industrial_pm successfully!")

connection.close()
