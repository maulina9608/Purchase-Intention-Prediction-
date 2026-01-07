# import libraries
import streamlit as st 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


# untuk menjalankan streamlit di EDA

# streamlit run src/eda.py
def run():
    st.title("Data Exploration")
    st.image('https://thumbs.dreamstime.com/b/conceptual-image-man-making-online-purchase-his-tablet-computer-view-screen-showing-shopping-cart-43861588.jpg')

    st.markdown("## Latar Belakang")
    st.markdown("""Dalam e-commerce, memahami niat pembelian pengunjung secara akurat menjadi kunci untuk meningkatkan konversi dan pendapatan. 
                   Banyak pengunjung mungkin menelusuri situs tanpa melakukan transaksi, sehingga perusahaan membutuhkan alat yang dapat memprediksi calon pembeli (buyer) secara real-time. 
                   Untuk itu, dibangun model machine learning berbasis supervised learning menggunakan Boosting. Model ini nantinya dapat digunakan untuk inference, 
                   membantu perusahaan menargetkan pengunjung dengan niat membeli, sehingga meningkatkan efektivitas promosi dan revenue""")

    # dataset

    st.markdown("## Dataset")
    data = pd.read_csv('./model_files/online_shoppers_intention.csv')
    data.drop_duplicates(inplace=True)

    # menampilkan dataset
    st.dataframe(data)

    st.markdown("EDA")
    st.markdown("Distribusi data buyer vs non-buyer")

    # menampilkan visualisasi
    fig = plt.figure(figsize=(6,4))
    sns.countplot(x='Revenue', data=data)
    plt.title('Distribusi Revenue')
    plt.xlabel('Revenue')
    plt.ylabel('Jumlah Sesi')
    st.pyplot(fig)

    # visualisasi berdasarkan user input
    st.markdown("## visualisasi berdasarkan user input")
    # st.write(data.columns.tolist())
    # membuat kolom option
    columns = data.columns.to_list()[0:8]
    option = st.selectbox('Pilih kolom',columns)

    # visualisasi
    fig = plt.figure(figsize=(16,5))
    sns.histplot(data[option],kde=True, bins=30)
    st.pyplot(fig)

if __name__ == '__main__':
    run()