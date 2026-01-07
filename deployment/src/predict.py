# import libraries
import streamlit as st 
import pickle
import pandas as pd
import numpy as np

# Load model
with open('./model_files/best_model.pkl', 'rb') as file_1:
    best_model = pickle.load(file_1)

def run():
    st.title('Buyer vs Nonbuyer Predictor')

    # Form input
    with st.form('player_data'):
        st.markdown('# Masukkan data dan behaviour user:')
        st.markdown('====================================================================')

        admin = st.number_input('Masukkan Administrative', min_value=0, max_value=27, value=10)
        admin_dur = st.number_input('Masukkan Administrative Duration', min_value=0, max_value=5000, value=1000)
        info = st.number_input('Masukkan Informational', min_value=0, max_value=100, value=10)
        info_dur = st.number_input('Masukkan Informational Duration', min_value=0, max_value=5000, value=1000)
        ProductRelated = st.number_input('Masukkan ProductRelated', min_value=0, max_value=1000, value=500)
        ProductRelated_Duration = st.number_input('Masukkan ProductRelated Duration', min_value=0, max_value=100000, value=50000)
        PageValues = st.number_input('Masukkan PageValues', min_value=0, max_value=1000, value=200)
        OperatingSystems = st.number_input('Masukkan OperatingSystems', min_value=1, max_value=8, value=5)
        Browser = st.number_input('Masukkan Browser', min_value=1, max_value=13, value=10)
        Region = st.number_input('Masukkan Region', min_value=1, max_value=9, value=5)
        TrafficType = st.number_input('Masukkan TrafficType', min_value=1, max_value=20, value=10)
        Weekend = st.number_input('Weekend or no', min_value=0, max_value=1, value=0)
        BounceRates = st.number_input('Pilih BounceRates', min_value=0.0, max_value=0.3, value=0.0, step=0.01)
        ExitRates = st.number_input('Pilih ExitRates', min_value=0.0, max_value=0.3, value=0.0, step=0.01)
        SpecialDay = st.number_input('Pilih SpecialDay', min_value=0, max_value=1, value=0)

        st.markdown('---')
        cat = ('Returning_Visitor', 'New_Visitor', 'Other')
        VisitorType = st.radio('Pilih VisitorType', cat, index=1)

        bulan = ('Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des')
        Month = st.radio('Pilih bulan', bulan, index=1)

        submit_btn = st.form_submit_button('Predict')

    if submit_btn:
        # Data inference as DataFrame
        data_inf = pd.DataFrame([{
            'Administrative': admin,
            'Administrative_Duration': admin_dur,
            'Informational': info,
            'Informational_Duration': info_dur,
            'ProductRelated': ProductRelated,
            'ProductRelated_Duration': ProductRelated_Duration,
            'BounceRates': BounceRates,
            'ExitRates': ExitRates,
            'PageValues': PageValues,
            'SpecialDay': SpecialDay,
            'Month': Month,
            'OperatingSystems': OperatingSystems,
            'Browser': Browser,
            'Region': Region,
            'TrafficType': TrafficType,
            'VisitorType': VisitorType,
            'Weekend': Weekend
        }])

        st.dataframe(data_inf)

        # Predict
        y_pred_inf = best_model.predict(data_inf)

        # Display result
        st.write(f'# Predicted Rating: {y_pred_inf[0]}')

if __name__ == '__main__':
    run()
