import logging

import numpy as np
import pandas as pd

from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.http import Http404

from .models import BulkPrediction


logger = logging.getLogger(__name__)


@login_required
def fraud_analytics(request):

    # Retrieve detection runs belonging to the user

    results = BulkPrediction.objects.filter(
        user=request.user,
        dataset__user=request.user
    ).select_related(
        'dataset'
    ).order_by('-created_at', '-id')

    selected_result = None
    selected_id = request.GET.get('result')

    # Select a detection result

    if selected_id:

        try:

            selected_id = int(selected_id)

            if not 1 <= selected_id <= 9223372036854775807:
                raise ValueError()

        except (ValueError, TypeError):

            raise Http404("Invalid detection result.")

        selected_result = results.filter(
            id=selected_id
        ).first()

        if selected_result is None:

            raise Http404("Detection result not found.")

    else:

        selected_result = results.first()

    # Default values

    statistics = {
        'total': 0,
        'analysed': 0,
        'genuine': 0,
        'fraud': 0,
        'skipped': 0,
        'fraud_rate': 0,
        'average_amount': 0,
        'suspicious_amount': 0,
        'highest_suspicious_amount': 0
    }

    suspicious_transactions = []

    chart_data = {}

    file_error = False

    if selected_result:

        statistics.update({

            'total':
                selected_result.total_transactions,

            'analysed':
                selected_result.analysed_transactions,

            'genuine':
                selected_result.genuine_transactions,

            'fraud':
                selected_result.fraud_transactions,

            'skipped':
                selected_result.skipped_transactions,

            'fraud_rate':
                selected_result.fraud_rate

        })

        # Prepare transaction distribution chart

        chart_data['distribution'] = {

            'genuine':
                selected_result.genuine_transactions,

            'fraud':
                selected_result.fraud_transactions,

            'skipped':
                selected_result.skipped_transactions

        }

        try:

            # Read the previously generated result CSV

            with selected_result.result_file.open('rb') as file:

                df = pd.read_csv(
                    file,
                    usecols=['Amount', 'Prediction']
                )

            # Assign original row numbers

            df['Row_Number'] = range(
                1,
                len(df) + 1
            )

            # Convert columns to numerical values

            df['Amount'] = pd.to_numeric(
                df['Amount'],
                errors='coerce'
            )

            df['Prediction'] = pd.to_numeric(
                df['Prediction'],
                errors='coerce'
            )

            # Retain valid transaction amounts

            df = df[
                np.isfinite(df['Amount'])
                & (df['Amount'] >= 0)
            ].copy()

            # Separate genuine and suspicious predictions

            genuine_df = df[
                df['Prediction'] == 0
            ]

            suspicious_df = df[
                df['Prediction'] == 1
            ]

            analysed_df = df[
                df['Prediction'].isin([0, 1])
            ]

            # Calculate transaction amount statistics

            if not analysed_df.empty:

                statistics['average_amount'] = round(
                    float(analysed_df['Amount'].mean()),
                    2
                )

            if not suspicious_df.empty:

                statistics['suspicious_amount'] = round(
                    float(suspicious_df['Amount'].sum()),
                    2
                )

                statistics['highest_suspicious_amount'] = round(
                    float(suspicious_df['Amount'].max()),
                    2
                )

            # Transaction amount ranges

            bins = [
                0,
                100,
                500,
                1000,
                5000,
                float('inf')
            ]

            labels = [
                '0-100',
                '100-500',
                '500-1000',
                '1000-5000',
                '5000+'
            ]

            genuine_ranges = pd.cut(
                genuine_df['Amount'],
                bins=bins,
                labels=labels,
                right=False
            ).value_counts(
                sort=False
            )

            suspicious_ranges = pd.cut(
                suspicious_df['Amount'],
                bins=bins,
                labels=labels,
                right=False
            ).value_counts(
                sort=False
            )

            chart_data['amount_distribution'] = {

                'labels': labels,

                'genuine': [
                    int(genuine_ranges.get(label, 0))
                    for label in labels
                ],

                'fraud': [
                    int(suspicious_ranges.get(label, 0))
                    for label in labels
                ]

            }

            # Average transaction amount comparison

            chart_data['average_amounts'] = {

                'genuine': round(
                    float(genuine_df['Amount'].mean()),
                    2
                ) if not genuine_df.empty else None,

                'fraud': round(
                    float(suspicious_df['Amount'].mean()),
                    2
                ) if not suspicious_df.empty else None

            }

            # Display top 20 suspicious transactions
            # ordered by transaction amount

            top_suspicious = suspicious_df.sort_values(
                'Amount',
                ascending=False
            ).head(20)

            for _, row in top_suspicious.iterrows():

                suspicious_transactions.append({

                    'row_number': int(
                        row['Row_Number']
                    ),

                    'amount': round(
                        float(row['Amount']),
                        2
                    ),

                    'status': 'Suspicious'

                })

        except (
            OSError,
            ValueError,
            KeyError,
            pd.errors.ParserError
        ):

            logger.exception(
                "Unable to read analytics result file."
            )

            file_error = True

    context = {

        'results': results,

        'selected_result': selected_result,

        'statistics': statistics,

        'chart_data': chart_data,

        'suspicious_transactions':
            suspicious_transactions,

        'file_error': file_error

    }

    return render(

        request,

        'fraud_analytics.html',

        context

    )