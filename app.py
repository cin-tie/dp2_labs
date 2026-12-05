import streamlit as st

st.set_page_config(
    page_title="Лабораторные работы ДП2",
    layout="wide",
)

pages = {
    "Главная": "pages/home.py",
    "Лабораторная работа №1": "pages/lab1.py",
    "Лабораторная работа №2": "pages/lab2.py",
    "Лабораторная работа №3": "pages/lab3.py",
    "Лабораторная работа №4": "pages/lab4.py",
    "Лабораторная работа №5": "pages/lab5.py",
    "Лабораторная работа №6": "pages/lab6.py",
    "Лабораторная работа №7": "pages/lab7.py",
    "Лабораторная работа №8": "pages/lab8.py",
}

page_list = []
for title, path in pages.items():
    page_list.append(st.Page(path, title=title, default=(title == "Главная")))

page = st.navigation(page_list)
page.run()
