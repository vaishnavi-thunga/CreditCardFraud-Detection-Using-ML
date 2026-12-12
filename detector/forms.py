import math

from django import forms
from .models import Dataset


# ==================================
# Dataset Upload Form
# ==================================

class DatasetUploadForm(forms.ModelForm):

    class Meta:

        model = Dataset

        fields = ['name', 'file']

        widgets = {

            'name': forms.TextInput(
                attrs={
                    'placeholder': 'Enter dataset name'
                }
            ),

            'file': forms.ClearableFileInput(
                attrs={
                    'accept': '.csv'
                }
            ),

        }

    def clean_file(self):

        file = self.cleaned_data['file']

        if not file.name.lower().endswith('.csv'):

            raise forms.ValidationError(
                "Only CSV files are allowed."
            )

        if file.size > 200 * 1024 * 1024:

            raise forms.ValidationError(
                "File size must not exceed 200 MB."
            )

        return file


# ==================================
# Transaction Prediction Form
# ==================================

class TransactionPredictionForm(forms.Form):

    Time = forms.FloatField(

        label="Transaction Time",

        min_value=0,

        widget=forms.NumberInput(
            attrs={
                'step': 'any',
                'placeholder': 'Enter transaction time'
            }
        )

    )

    Amount = forms.FloatField(

        label="Transaction Amount",

        min_value=0,

        widget=forms.NumberInput(
            attrs={
                'step': 'any',
                'placeholder': 'Enter transaction amount'
            }
        )

    )

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        for i in range(1, 29):

            self.fields[f'V{i}'] = forms.FloatField(

                label=f'V{i}',

                widget=forms.NumberInput(
                    attrs={
                        'step': 'any',
                        'placeholder': f'Enter V{i}'
                    }
                )

            )

        self.order_fields(

            ['Time'] +

            [f'V{i}' for i in range(1, 29)] +

            ['Amount']

        )

    def clean(self):

        cleaned_data = super().clean()

        for name, value in list(cleaned_data.items()):

            if value is not None and not math.isfinite(value):

                self.add_error(
                    name,
                    "Enter a finite numerical value."
                )

        return cleaned_data

class HMMPredictionForm(forms.Form):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        for i in range(1, 6):

            label = f"Previous Transaction {i}"

            if i == 5:
                label = "Current Transaction Amount"

            self.fields[f'amount{i}'] = forms.FloatField(

                label=label,

                min_value=0,

                widget=forms.NumberInput(attrs={

                    'step': 'any',

                    'placeholder': 'Enter transaction amount',

                    'class': 'form-control'

                })

            )

    def clean(self):

        cleaned_data = super().clean()

        for name, value in list(cleaned_data.items()):

            if value is not None and not math.isfinite(value):

                self.add_error(
                    name,
                    "Enter a valid finite amount."
                )

        return cleaned_data

class BulkPredictionForm(forms.Form):

    algorithms = forms.MultipleChoiceField(

        choices=[

            ('naive_bayes', 'Gaussian Naive Bayes'),

            ('autoencoder', 'Autoencoder'),

            ('hmm', 'Hidden Markov Model')

        ],

        widget=forms.CheckboxSelectMultiple,

        required=True

    )

    def __init__(
        self,
        *args,
        allowed_algorithms=None,
        **kwargs
    ):

        super().__init__(*args, **kwargs)

        if allowed_algorithms is not None:

            self.fields['algorithms'].choices = [

                (value, label)

                for value, label in
                self.fields['algorithms'].choices

                if value in allowed_algorithms

            ]