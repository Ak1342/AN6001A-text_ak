import gradio as gr, os,joblib

def predict(headline):
  vectorizer = joblib.load('vectorizer.pkl')
  model = joblib.load('model.pkl')
  r = vectorizer.transform([headline])
  pred = model.predict(r)
  return pred[0]


iface=gr.Interface(fn=predict, inputs='text', outputs='text')
iface.launch(server_name="0.0.0.0")
