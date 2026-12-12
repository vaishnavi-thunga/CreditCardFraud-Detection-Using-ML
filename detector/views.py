
import logging
import uuid

import pandas as pd

from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.core.files.base import ContentFile
from django.http import FileResponse, Http404
from django.db import transaction
from django.db.models import Sum
from django.core.paginator import Paginator
from django.utils.dateparse import parse_date

from .models import Dataset, Prediction, BulkPrediction

from .forms import (
    DatasetUploadForm,
    TransactionPredictionForm,
    HMMPredictionForm,
    BulkPredictionForm
)

from ml_engine.bulk_prediction import (
    validate_dataset,
    compatible_algorithms,
    run_bulk_prediction
)


logger = logging.getLogger(__name__)


# ==========================================
# 1. DATASET UPLOAD
# ==========================================

@login_required
def upload_dataset(request):

    if request.method == 'POST':

        form = DatasetUploadForm(
            request.POST,
            request.FILES
        )

        if form.is_valid():

            uploaded_file = form.cleaned_data['file']

            try:

                df = pd.read_csv(uploaded_file)

                df, dataset_type = validate_dataset(df)

                has_labels = 'Class' in df.columns

                total = len(df)

                genuine = 0
                fraud = 0

                if has_labels:

                    genuine = int(
                        (df['Class'] == 0).sum()
                    )

                    fraud = int(
                        (df['Class'] == 1).sum()
                    )

                uploaded_file.seek(0)

                dataset = form.save(commit=False)

                dataset.user = request.user

                dataset.dataset_type = dataset_type

                dataset.has_labels = has_labels

                dataset.total_transactions = total

                dataset.genuine_transactions = genuine

                dataset.fraud_transactions = fraud

                dataset.save()

                messages.success(
                    request,
                    "Dataset uploaded successfully."
                )

                return redirect('dataset_history')

            except (ValueError, TypeError) as error:

                form.add_error('file', str(error))

            except Exception:

                logger.exception("Dataset upload failed")

                form.add_error(
                    'file',
                    "Unable to process the CSV dataset."
                )

    else:

        form = DatasetUploadForm()

    return render(
        request,
        'upload_dataset.html',
        {'form': form}
    )


# ==========================================
# 2. DATASET HISTORY
# ==========================================

@login_required
def dataset_history(request):

    datasets = Dataset.objects.filter(
        user=request.user
    ).order_by('-uploaded_at')

    context = {
        'datasets': datasets,
        'dataset_count': datasets.count()
    }

    return render(
        request,
        'dataset_history.html',
        context
    )


# ==========================================
# 3. NAIVE BAYES INDIVIDUAL PREDICTION
# ==========================================

@login_required
def fraud_prediction(request):

    if request.method == 'POST':

        form = TransactionPredictionForm(
            request.POST
        )

        if form.is_valid():

            try:

                from ml_engine.prediction import (
                    predict_transaction
                )

                transaction_data = form.cleaned_data

                result = predict_transaction(
                    transaction_data
                )

                prediction = Prediction.objects.create(

                    user=request.user,

                    amount=transaction_data['Amount'],

                    transaction_time=transaction_data['Time'],

                    algorithm='Gaussian Naive Bayes',

                    prediction=int(result['prediction']),

                    fraud_probability=float(
                        result['fraud_probability']
                    ),

                    genuine_probability=float(
                        result['genuine_probability']
                    )

                )

                return redirect(
                    'prediction_result',
                    prediction_id=prediction.id
                )

            except Exception:

                logger.exception(
                    "Naive Bayes prediction failed"
                )

                form.add_error(
                    None,
                    "Unable to complete the prediction."
                )

    else:

        form = TransactionPredictionForm()

    return render(
        request,
        'prediction.html',
        {'form': form}
    )


# ==========================================
# 4. INDIVIDUAL PREDICTION RESULT
# ==========================================

@login_required
def prediction_result(request, prediction_id):

    prediction = get_object_or_404(
        Prediction,
        id=prediction_id,
        user=request.user
    )

    return render(
        request,
        'prediction_result.html',
        {
            'prediction': prediction,
            'result': prediction
        }
    )


# ==========================================
# 5. HIDDEN MARKOV MODEL PREDICTION
# ==========================================

@login_required
def hmm_prediction_view(request):

    result = None

    if request.method == 'POST':

        form = HMMPredictionForm(request.POST)

        if form.is_valid():

            try:

                import numpy as np

                from ml_engine.hmm_prediction import (
                    load_hmm_artifacts
                )

                amounts = [
                    form.cleaned_data[f'amount{i}']
                    for i in range(1, 6)
                ]

                model, scaler, threshold = (
                    load_hmm_artifacts()
                )

                values = np.log1p(
                    amounts
                ).reshape(-1, 1)

                scaled = scaler.transform(values)

                score = float(
                    model.score_windows(
                        scaled.reshape(1, 5, 1)
                    )[0]
                )

                prediction = int(score > threshold)

                result = {

                    'prediction': prediction,

                    'anomaly_score': score,

                    'threshold': float(threshold),

                    'label': (
                        'Suspicious'
                        if prediction == 1
                        else 'Genuine'
                    ),

                    'amounts': amounts

                }

            except Exception:

                logger.exception(
                    "HMM prediction failed"
                )

                form.add_error(
                    None,
                    "Unable to complete HMM prediction."
                )

    else:

        form = HMMPredictionForm()

    return render(
        request,
        'hmm_prediction.html',
        {
            'form': form,
            'result': result
        }
    )


# ==========================================
# 6. AUTOENCODER PREDICTION
# ==========================================

@login_required
def autoencoder_prediction_view(request):

    result = None

    if request.method == 'POST':

        form = TransactionPredictionForm(
            request.POST
        )

        if form.is_valid():

            try:

                from ml_engine.bulk_prediction import (
                    bulk_autoencoder
                )

                df = pd.DataFrame([
                    form.cleaned_data
                ])

                output = bulk_autoencoder(df)

                row = output.iloc[0]

                prediction = int(row['Prediction'])

                result = {

                    'prediction': prediction,

                    'reconstruction_error': float(
                        row['Reconstruction_Error']
                    ),

                    'threshold': float(
                        row['Threshold']
                    ),

                    'label': (
                        'Suspicious'
                        if prediction == 1
                        else 'Genuine'
                    )

                }

            except Exception:

                logger.exception(
                    "Autoencoder prediction failed"
                )

                form.add_error(
                    None,
                    "Unable to complete Autoencoder prediction."
                )

    else:

        form = TransactionPredictionForm()

    return render(
        request,
        'autoencoder_prediction.html',
        {
            'form': form,
            'result': result
        }
    )


# ==========================================
# 7. AUTOMATIC BULK FRAUD DETECTION
# ==========================================

@login_required
def bulk_prediction_view(request, dataset_id):

    dataset = get_object_or_404(
        Dataset,
        id=dataset_id,
        user=request.user
    )

    allowed_algorithms = compatible_algorithms(
        dataset.dataset_type
    )

    if request.method == 'POST':

        form = BulkPredictionForm(
            request.POST,
            allowed_algorithms=allowed_algorithms
        )

        if form.is_valid():

            algorithms = form.cleaned_data['algorithms']

            saved_files = []

            try:

                with dataset.file.open('rb') as file:

                    df = pd.read_csv(file)

                df, dataset_type = validate_dataset(df)

                with transaction.atomic():

                    for algorithm in algorithms:

                        output, summary = run_bulk_prediction(
                            df,
                            algorithm
                        )

                        result = BulkPrediction(

                            user=request.user,

                            dataset=dataset,

                            algorithm=algorithm,

                            total_transactions=summary['total'],

                            analysed_transactions=summary['analysed'],

                            genuine_transactions=summary['genuine'],

                            fraud_transactions=summary['fraud'],

                            skipped_transactions=summary['skipped'],

                            fraud_rate=summary['fraud_rate']

                        )

                        filename = (
                            f"dataset_{dataset.id}_"
                            f"{algorithm}_"
                            f"{uuid.uuid4().hex}.csv"
                        )

                        csv_content = output.to_csv(
                            index=False
                        )

                        result.result_file.save(
                            filename,
                            ContentFile(
                                csv_content.encode('utf-8')
                            ),
                            save=False
                        )

                        saved_files.append((
                            result.result_file.storage,
                            result.result_file.name
                        ))

                        result.save()

                messages.success(
                    request,
                    "Fraud detection completed successfully."
                )

                return redirect(
                    'bulk_results',
                    dataset_id=dataset.id
                )

            except Exception:

                for storage, filename in saved_files:

                    try:

                        storage.delete(filename)

                    except OSError:

                        logger.exception(
                            "Unable to clean up result file"
                        )

                logger.exception(
                    "Bulk fraud detection failed"
                )

                form.add_error(
                    None,
                    "Unable to analyse the dataset. "
                    "Check the dataset and trained models."
                )

    else:

        form = BulkPredictionForm(
            allowed_algorithms=allowed_algorithms
        )

    context = {
        'dataset': dataset,
        'form': form,
        'allowed_algorithms': allowed_algorithms
    }

    return render(
        request,
        'bulk_prediction.html',
        context
    )


# ==========================================
# 8. FRAUD DETECTION RESULTS AND ANALYTICS
# ==========================================

@login_required
def bulk_results(request, dataset_id):

    dataset = get_object_or_404(
        Dataset,
        id=dataset_id,
        user=request.user
    )

    results = BulkPrediction.objects.filter(
        user=request.user,
        dataset=dataset
    ).order_by('-created_at')

    # Phase 10:
    # Display a specific historical detection run

    run_id = request.GET.get('run')

    if run_id:

        try:

            run_id = int(run_id)

            if not 1 <= run_id <= 9223372036854775807:

                raise ValueError()

        except (ValueError, TypeError):

            raise Http404("Invalid detection record.")

        selected_result = get_object_or_404(
            results,
            id=run_id
        )

        results = results.filter(
            id=selected_result.id
        )

    # Prepare graphical results

    result_cards = []

    chart_data = []

    comparison_data = []

    seen_algorithms = set()

    for result in results:

        card = {

            'id': result.id,

            'algorithm': result.get_algorithm_display(),

            'created_at': result.created_at,

            'total': result.total_transactions,

            'analysed': result.analysed_transactions,

            'genuine': result.genuine_transactions,

            'fraud': result.fraud_transactions,

            'skipped': result.skipped_transactions,

            'fraud_rate': result.fraud_rate,

            'suspicious_transactions': []

        }

        graph = {

            'id': result.id,

            'algorithm': result.get_algorithm_display(),

            'genuine': result.genuine_transactions,

            'fraud': result.fraud_transactions,

            'skipped': result.skipped_transactions

        }

        try:

            with result.result_file.open('rb') as file:

                df = pd.read_csv(
                    file,
                    usecols=['Amount', 'Prediction']
                )

            df['Row_Number'] = range(
                1,
                len(df) + 1
            )

            suspicious = df[
                df['Prediction'] == 1
            ].head(20)

            for _, row in suspicious.iterrows():

                card['suspicious_transactions'].append({

                    'row_number': int(
                        row['Row_Number']
                    ),

                    'amount': float(
                        row['Amount']
                    ),

                    'result': 'Suspicious'

                })

        except (
            OSError,
            ValueError,
            KeyError,
            pd.errors.ParserError
        ):

            card['file_error'] = True

        result_cards.append(card)

        chart_data.append(graph)

        if result.algorithm not in seen_algorithms:

            comparison_data.append({

                'algorithm': result.get_algorithm_display(),

                'genuine': result.genuine_transactions,

                'fraud': result.fraud_transactions,

                'skipped': result.skipped_transactions,

                'fraud_rate': result.fraud_rate

            })

            seen_algorithms.add(
                result.algorithm
            )

    context = {

        'dataset': dataset,

        'results': results,

        'result_cards': result_cards,

        'chart_data': chart_data,

        'comparison_data': comparison_data

    }

    return render(
        request,
        'bulk_results.html',
        context
    )


# ==========================================
# 9. DOWNLOAD BULK PREDICTION CSV
# ==========================================

@login_required
def download_bulk_result(request, result_id):

    result = get_object_or_404(
        BulkPrediction,
        id=result_id,
        user=request.user,
        dataset__user=request.user
    )

    if not result.result_file:

        raise Http404(
            "Prediction result file not found."
        )

    try:

        file = result.result_file.open('rb')

    except OSError:

        raise Http404(
            "Prediction result file not found."
        )

    filename = (
        f"dataset_{result.dataset.id}_"
        f"{result.algorithm}_"
        f"{result.id}_results.csv"
    )

    return FileResponse(
        file,
        as_attachment=True,
        filename=filename,
        content_type='text/csv'
    )


# ==========================================
# 10. TRANSACTION HISTORY
# ==========================================

@login_required
def transaction_history(request):

    # Retrieve previous detection records

    records = BulkPrediction.objects.filter(

        user=request.user,

        dataset__user=request.user

    ).select_related(
        'dataset'
    ).order_by('-created_at', '-id')

    # Calculate overall statistics

    statistics = records.aggregate(

        analysed=Sum('analysed_transactions'),

        genuine=Sum('genuine_transactions'),

        fraud=Sum('fraud_transactions'),

        skipped=Sum('skipped_transactions')

    )

    total_runs = records.count()

    # Retrieve search and filter values

    search = request.GET.get(
        'search', ''
    ).strip()

    algorithm = request.GET.get(
        'algorithm', ''
    )

    status = request.GET.get(
        'status', ''
    )

    date_from = request.GET.get(
        'date_from', ''
    )

    date_to = request.GET.get(
        'date_to', ''
    )

    # Search by dataset name

    if search:

        records = records.filter(
            dataset__name__icontains=search
        )

    # Filter by algorithm

    allowed_algorithms = dict(
        BulkPrediction.ALGORITHM_CHOICES
    )

    if algorithm in allowed_algorithms:

        records = records.filter(
            algorithm=algorithm
        )

    # Filter by detection status

    if status == 'suspicious':

        records = records.filter(
            fraud_transactions__gt=0
        )

    elif status == 'genuine':

        records = records.filter(
            fraud_transactions=0,
            analysed_transactions__gt=0
        )

    elif status == 'skipped':

        records = records.filter(
            skipped_transactions__gt=0
        )

    # Filter by date

    try:

        start_date = (
            parse_date(date_from)
            if date_from else None
        )

        end_date = (
            parse_date(date_to)
            if date_to else None
        )

        if date_from and start_date is None:

            raise ValueError()

        if date_to and end_date is None:

            raise ValueError()

        if (
            start_date and end_date
            and start_date > end_date
        ):

            messages.error(
                request,
                "Start date cannot be after end date."
            )

        else:

            if start_date:

                records = records.filter(
                    created_at__date__gte=start_date
                )

            if end_date:

                records = records.filter(
                    created_at__date__lte=end_date
                )

    except ValueError:

        messages.error(
            request,
            "Please enter valid dates."
        )

    # Pagination: 10 records per page

    paginator = Paginator(records, 10)

    page_number = request.GET.get('page')

    page_obj = paginator.get_page(page_number)

    # Preserve filters during pagination

    query_params = request.GET.copy()

    query_params.pop('page', None)

    # Prepare template data

    context = {

        'page_obj': page_obj,

        'total_runs': total_runs,

        'total_analysed': statistics['analysed'] or 0,

        'total_genuine': statistics['genuine'] or 0,

        'total_fraud': statistics['fraud'] or 0,

        'total_skipped': statistics['skipped'] or 0,

        'filtered_count': paginator.count,

        'algorithm_choices':
            BulkPrediction.ALGORITHM_CHOICES,

        'search': search,

        'selected_algorithm': algorithm,

        'selected_status': status,

        'date_from': date_from,

        'date_to': date_to,

        'query_string': query_params.urlencode()

    }

    return render(
        request,
        'transaction_history.html',
        context
    )
